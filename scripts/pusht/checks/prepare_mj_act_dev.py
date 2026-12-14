"""为 ACT 离线对照配对开发布局首帧，只恢复初态、渲染，不执行策略或仿真步。"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import h5py
import mujoco as mj
import numpy as np

from mlpj.pusht import mj_cameras as cam
from mlpj.pusht.mj_env import CONFIG, ROOT, ROBOT, PushTEnv

TRAIN = ROOT / "outputs/pusht/train/train50_absolute_early_b8_v1"
EVAL = ROOT / "outputs/pusht/eval"
ORDER = ("left_arm_joint_state", "left_ee_joint_state", "right_arm_joint_state", "right_ee_joint_state")
RGB_SHAPE = (3, cam.HEIGHT, cam.WIDTH, 3)
CHECKPOINT = "12343364deaa71254148e23bb2c00f570cf663f331ca3962e919a27451ff5020"
STATS = "f133a301b5b56bf4fe55cc392ab5e7b996bba353d1c2b47500ae6ace5862f5e2"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def array_hash(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def require(ok, what):
    if not ok:
        raise ValueError(what)


def pack(row):
    parts = [np.asarray(row[k], dtype=np.float64) for k in ORDER]
    require([p.shape for p in parts] == [(6,), (1,), (6,), (1,)], "关节维度不是 6+1+6+1")
    packed = np.concatenate(parts)
    require(np.isfinite(packed).all(), "关节含有非有限值")
    return packed


def read_initial(layout, horizon):
    """一个前向事件对应连续 horizon 个原始缓存动作。记录实际输入，不从 MP4 截帧。"""
    directory = EVAL / f"absolute_early_b8_h{horizon}_dev_v1/layout_{layout:02d}"
    server = directory / "server"
    client = directory / "client"
    protocol = json.loads((server / "protocol.json").read_text())
    cp = json.loads((client / "protocol.json").read_text())
    require(cp["server_protocol_sha256"] == sha(server / "protocol.json"), f"策略绑定不一致 {server}")
    for entry in (protocol, cp):
        require(entry["checkpoint_name"] == "policy_best.ckpt" and
                entry["checkpoint_sha256"] == CHECKPOINT and entry["stats_sha256"] == STATS,
                f"权重或统计量不同 {directory}")
    cfg = protocol["model"]
    require(protocol["execution_horizon"] == horizon and protocol["action_representation"] == "absolute"
            and not cfg["temporal_agg"] and cfg["chunk_size"] == 50 and cfg["action_dim"] == 14
            and cfg["dec_layers"] == 7 and tuple(cfg["camera_names"]) == cam.CAMERAS,
            f"ACT 协议不符 {server}")

    log = json.loads((client / "result.json").read_text())
    first = log["steps"][0]
    require(log["layout_id"] == layout and first["before"] == log["initial"],
            f"布局或记录首帧不同 {client}")
    with (server / "observation_events.jsonl").open() as f:
        event = json.loads(next(f))
    require(event["sequence"] == 1 and event["cameras"] == first["sent_cameras"]
            and event["state"] == first["sent_state"], f"客户端与服务端首帧不同 {client}")
    with (server / "forward_events.jsonl").open() as f:
        forward = json.loads(next(f))
    require(forward["request_index"] == forward["observation_sequence"] == 1
            and forward["model_t"] == 0, f"首帧没有前向 {server}")
    with np.load(server / "received_observation.npz", allow_pickle=False) as f:
        rgb = np.stack([f[key] for key in cam.CAMERAS])
    require(rgb.shape == RGB_SHAPE and rgb.dtype == np.uint8, f"首帧图像格式错误 {server}")
    rgb_hash = {k: array_hash(img) for k, img in zip(cam.CAMERAS, rgb)}
    require(all(rgb_hash[k] == event["cameras"][k]["sha256"] for k in cam.CAMERAS),
            f"首帧 RGB 与历史接收记录不一致 {server}")

    # 真正渲染用的双指实测值（米）与送入策略的归一化夹爪观测不同，分别保留。
    initial = log["initial"]
    q16 = np.array([v for side in ("left_arm", "right_arm") for group in ("arm", "gripper")
                    for v in initial["robots"][side][group]], dtype=np.float64)
    qpos = pack(event["state"])
    require(q16.shape == (16,) and np.array_equal(q16[:6], qpos[:6])
            and np.array_equal(q16[8:14], qpos[7:13]), f"两臂关节与策略状态不同 {server}")
    t, pad = (np.array(initial["objects"][k], dtype=np.float64) for k in ("t", "target_t"))
    require(t.shape == pad.shape == (7,) and np.isfinite(np.r_[q16, t, pad]).all(), "初态错误")

    actions = []
    with (server / "action_events.jsonl").open() as f:
        for slot in range(horizon):
            a = json.loads(next(f))
            step = log["steps"][slot]
            require(a["request_index"] == a["observation_sequence"] == step["action_index"] == slot + 1
                    and a["model_t_before"] == a["cached_slot"] == slot
                    and a["actual_forwards_this_request"] == int(slot == 0)
                    and a["cache_action_max_abs_error"] == 0
                    and a["actions"] == [step["action"]], f"缓存或实发动作不一致 {server}, slot={slot}")
            actions.append(pack(a["actions"][0]))
    raw = np.stack(actions)
    paths = [server / n for n in ("protocol.json", "observation_events.jsonl", "action_events.jsonl",
                                  "forward_events.jsonl", "received_observation.npz", "server_source.py")]
    paths.extend([client / "protocol.json", client / "result.json"])
    record = {
        "source": directory.relative_to(ROOT).as_posix(),
        "sha256": {p.relative_to(directory).as_posix(): sha(p) for p in paths},
        "rgb_sha256": rgb_hash, "qpos_sha256": array_hash(qpos), "forward_event": forward,
        "historical_sha256": array_hash(raw), "verified_slots": horizon,
    }
    return rgb, qpos, q16, t, pad, raw, record


def prepare(output):
    if output.exists():
        raise FileExistsError(output)
    require(cam.CAMERAS == ("cam_head", "cam_right_wrist", "cam_left_wrist"), "相机顺序变化")
    require(sha(TRAIN / "policy_best.ckpt") == CHECKPOINT and sha(TRAIN / "dataset_stats.pkl") == STATS,
            "历史策略权重或统计量绑定不符")
    code = [Path(__file__).resolve(), ROOT / "src/mlpj/pusht/mj_env.py",
            Path(cam.__file__).resolve(), CONFIG, ROOT / cam.WOOD, ROBOT / "X5A.urdf",
            TRAIN / "sources/xpolicylab.diff", *sorted((ROBOT / "meshes").glob("*.STL"))]
    records = []
    manifest = {
        "scope": "Development 00-09 only, paired initial views, no model inference or simulation steps",
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "sha256": {p.relative_to(ROOT).as_posix(): sha(p) for p in code},
        "checkpoint_sha256": CHECKPOINT, "stats_sha256": STATS,
        "cameras": cam.CAMERAS, "color": "RGB uint8 HWC", "pose": "xyz wxyz", "order": ORDER,
        "qpos": "float64 state in observation_events.jsonl[0] for h50",
        "historical": "First 50 returned absolute actions, denormalized, before gripper clipping",
        "render_state": "h50 client before first command, both fingers measured in m",
        "mujoco": mj.__version__, "MUJOCO_GL": os.environ.get("MUJOCO_GL"),
        "numpy": np.__version__, "h5py": h5py.__version__, "layouts": records,
    }
    env = PushTEnv(layout_id=0, cameras=True)
    samples = []
    with mj.Renderer(env.model, height=cam.HEIGHT, width=cam.WIDTH) as renderer:
        for layout in range(10):
            rgb, qpos, q16, t, pad, act, rec = read_initial(layout, 50)
            alt, alt_qpos, _, _, _, short, alt_rec = read_initial(layout, 5)
            same_rgb = np.array_equal(rgb, alt)
            same_q = np.array_equal(qpos, alt_qpos)
            identical_input = same_rgb and same_q
            diff = float(np.max(np.abs(act[:5] - short))) if identical_input else None
            if identical_input:
                require(diff < 1e-5, f"h5/h50 相同观测前 5 步不一致 {layout}")
            env.reset(q16=q16, t_pose=t, pad_pose=pad)
            rendered = cam.render_rgb(renderer, env.data)
            mj_rgb = np.stack([rendered[k] for k in cam.CAMERAS])
            require(env.data.time == 0 and np.array_equal(env.data.qpos[:16], q16)
                    and all(img.std() > 1 for img in mj_rgb), f"初态恢复或渲染失败 {layout}")
            records.append({
                "layout_id": layout, "h50": rec, "h5": alt_rec, "same_rgb": same_rgb,
                "same_qpos": same_q, "identical_input": identical_input,
                "same_input_first5_max_abs_error": diff, "render_q16": q16.tolist(),
                "render_rgb_sha256": {k: array_hash(rendered[k]) for k in cam.CAMERAS},
            })
            samples.append(dict(layout_id=layout, isaac_rgb=rgb, mujoco_rgb=mj_rgb,
                                qpos=qpos, historical=act, t_pose=t, pad_pose=pad))
    manifest["h5_matched_inputs"] = sum(r["identical_input"] for r in records)
    output.mkdir(parents=True, exist_ok=False)
    path = output / "pairs.h5"
    with h5py.File(path, "x") as f:
        for name in samples[0]:
            data = np.stack([s[name] for s in samples])
            f.create_dataset(name, data=data, fletcher32=True)
        f.attrs["camera_names"] = cam.CAMERAS
        f.attrs["action_order"] = ORDER
    with h5py.File(path, "r") as f:
        for i, s in enumerate(samples):
            for k, value in s.items():
                require(np.array_equal(f[k][i], value), f"数据回读不一致 {k} {i}")
    manifest["pairs_sha256"] = sha(path)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(f"{path}: {len(samples)} pairs, {manifest['h5_matched_inputs']} matching h5/h50 inputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="新的输出目录")
    prepare(parser.parse_args().output)
