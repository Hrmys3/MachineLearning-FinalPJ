"""固定 92 专家逐帧配对数据。仅恢复动作前状态和渲染，不运行策略或物理回放。"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import h5py
import mujoco as mj
import numpy as np

from mlpj.pusht.mj_cameras import CAMERAS, HEIGHT, WIDTH, WOOD, render_rgb
from mlpj.pusht.mj_env import CONFIG, ROBOT, ROOT, PushTEnv, native_target
from mlpj.pusht.mj_reference import load_reference

N = 373
EXPERT = Path("data/pusht/fixed_layout92_expert_v1/episode_0000000.hdf5")
INFO = EXPERT.with_name("manifest.json")
LOG = Path("outputs/pusht/checks/push92_expert_aujnbr8m/replay/result.json")
UPSTREAM = Path("third_party/pusht/RoboDojo")
KEYS = tuple(f"{s}_{p}_joint_state" for s in ("left", "right") for p in ("arm", "ee"))
RGB = ("isaac_rgb", "mujoco_rgb")
SHAPE = (HEIGHT, WIDTH, 3)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def rgb_hash(image):
    if image.dtype != np.uint8 or image.shape != SHAPE:
        raise ValueError("需要 480×640×3 RGB uint8 图像")
    return hashlib.sha256(image.tobytes()).hexdigest()


def equal(actual, expected, label):
    if not np.array_equal(actual, expected) or not np.isfinite(actual).all():
        raise ValueError(f"{label} 未逐元素对齐或含非有限值")


def verify_source(f):
    # load_reference 同时检查时间、动作序号、前后状态连续性和原生控制目标。
    ref = load_reference("fixed92")
    rows = json.loads(LOG.read_bytes())["steps"]
    if len(rows) != N or f["additional_info/frequency"][()] != 25:
        raise ValueError("示范步数或控制频率不符")
    for camera in CAMERAS:
        vision = f[f"vision/{camera}"]
        if len(vision["colors"]) != N or tuple(vision["shape"][:]) != SHAPE:
            raise ValueError(f"{camera} 帧数或图像形状异常")
    q = np.hstack([f[f"state/{k}s"][:] for k in KEYS])
    act = np.hstack([f[f"action/{k}s"][:] for k in KEYS])
    sent = np.array([[v for k in KEYS for v in row["sent_state"][k]] for row in rows])
    goals = np.array([[v for k in KEYS for v in row["native_control_targets"][k]["position"]]
                      for row in rows])
    equal(q, sent, "state 与 sent_state")
    equal(q[:, np.r_[0:6, 7:13]], ref.q[:-1, np.r_[0:6, 8:14]], "动作前两臂关节")
    equal(act, ref.actions, "action 与实发命令")
    equal(np.stack([native_target(a) for a in act]), goals, "双指映射与原生位置目标")
    equal(f["diagnostics/t_after"][:], ref.t[1:], "T 块动作后位姿")
    equal(f["diagnostics/target_t_after"][:], ref.pad[1:], "目标垫动作后位姿")
    equal(f["diagnostics/coverage_after"][:], ref.coverage, "动作后覆盖率")
    previous = np.vstack((np.ones(2), act[:-1, [6, 13]]))
    g = q[:, [6, 13]]
    measured = ref.q[:-1, [6, 7, 14, 15]]
    delta = g[:, [0, 0, 1, 1]] - (measured + .01) / .054
    checks = dict(state_vs_sent_state_max_abs=0., arm_vs_before_max_abs=0.,
                  action_vs_log_max_abs=0., native_target_max_abs=0., diagnostics_max_abs=0.,
                  gripper_state_vs_measured_max_abs=float(np.abs(delta).max()),
                  gripper_state_vs_previous_command_mismatch=np.flatnonzero(
                      np.any(g != previous, axis=1)).tolist())
    arrays = dict(frame_index=np.arange(N), qpos=q, qpos16=ref.q[:-1],
                  action=ref.actions, hdf5_action=act, native_target16=goals,
                  t_pose=ref.t[:-1], pad_pose=ref.pad[:-1], coverage_after=ref.coverage)
    return arrays, checks, rows, ref.metadata


def write_pairs(f, path, output, arrays, rows):
    sys.path.insert(0, str(UPSTREAM.resolve()))
    from XPolicyLab.utils.process_data import decode_image_bit

    env = PushTEnv(5, cameras=True)
    (output / "scene.xml").write_text(env.xml)
    encoded = {c: f[f"vision/{c}/colors"] for c in CAMERAS}
    records = []
    with h5py.File(path, "x") as out, mj.Renderer(env.model, height=HEIGHT, width=WIDTH) as renderer:
        out.attrs["cameras"] = CAMERAS
        out.attrs["frames"] = N
        out.attrs["hz"] = 25
        out.attrs["layout"] = "fixed92"
        out.attrs["timing"] = "state and RGB before action at the same 0-based index"
        for key, data in arrays.items():
            out.create_dataset(key, data=data)
        # 单张图一个块，切片按帧读取，无需在内存中解压整条示范。
        images = [out.create_dataset(k, shape=(N, len(CAMERAS), *SHAPE), dtype=np.uint8,
                                     chunks=(1, 1, *SHAPE), compression="lzf", fletcher32=True)
                  for k in RGB]
        for i, row in enumerate(rows):
            env.reset(arrays["qpos16"][i], arrays["t_pose"][i], arrays["pad_pose"][i])
            equal(env.data.qpos[:16], arrays["qpos16"][i], "MuJoCo 复位关节")
            views = render_rgb(renderer, env.data)
            for j, c in enumerate(CAMERAS):
                jpeg = encoded[c][i]
                a, b = decode_image_bit(jpeg), views[c]
                image_sha, render_sha = rgb_hash(a), rgb_hash(b)
                images[0][i, j], images[1][i, j] = a, b
                records.append(dict(frame=i, camera=c,
                                    jpeg_sha256=hashlib.sha256(jpeg.tobytes()).hexdigest(),
                                    source_sent_camera_sha256=row["sent_cameras"][c]["sha256"],
                                    isaac_rgb_sha256=image_sha, mujoco_rgb_sha256=render_sha,
                                    rgb_mae=float(np.abs(a.astype(np.int16) - b).mean())))
            if i % 50 == 0 or i == N - 1:
                print(f"paired {i+1}/{N}", flush=True)
    with (output / "images.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    return records


def check_output(path, arrays, records):
    with h5py.File(path, "r") as f:
        if tuple(f.attrs["cameras"]) != CAMERAS or len(records) != N * len(CAMERAS):
            raise ValueError("相机顺序或记录数量错误")
        for key, data in arrays.items():
            equal(f[key][:], data, f"回读 {key}")
        for record in records:
            i = record["frame"]
            j = CAMERAS.index(record["camera"])
            for k in RGB:
                if rgb_hash(f[k][i, j]) != record[k + "_sha256"]:
                    raise ValueError(f"图像回读不符 {i} {j} {k}")
        return {k: dict(shape=v.shape, dtype=str(v.dtype)) for k, v in f.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="独立的新目录")
    output = parser.parse_args().output
    if Path.cwd() != ROOT or output.exists():
        parser.error("请从仓库根目录运行，使用新的输出目录")
    cv2.setNumThreads(1)
    src = ROOT / "src/mlpj/pusht"
    files = [Path(__file__).resolve(), *(src / k for k in
             ("mj_env.py", "mj_cameras.py", "mj_reference.py")), CONFIG,
             UPSTREAM / "XPolicyLab/utils/process_data.py", EXPERT, INFO, LOG,
             ROBOT / "X5A.urdf", *sorted((ROBOT / "meshes").glob("*.STL")), WOOD,
             WOOD.parents[2] / "Eval_Layout/RoboDojo/arx_x5/0/push_T_5.json"]
    inputs = {str(p.resolve().relative_to(ROOT)): digest(p) for p in files}
    if (inputs[str(EXPERT)] != json.loads(INFO.read_text())["episode_sha256"]
            or inputs[str(EXPERT)] != "ffa4a476d3b5996c555ff511a7ac9aa362b0639f2a23a936c87a666c5b9a158c"
            or inputs[str(LOG)] != "48f4f6333e484c179294dd2a3fb8d0d874c367fbdb8a9dac9fb0979639966498"):
        raise ValueError("fixed92 示范或历史回放记录与核验版本不同")
    path = output / "pairs.h5"
    with h5py.File(EXPERT) as f:
        arrays, checks, rows, source = verify_source(f)
        print("verified", checks, flush=True)
        output.mkdir(parents=True)
        (output / "sources").mkdir()
        for p in files:
            if p.suffix in (".py", ".yaml"):
                shutil.copy2(p, output / "sources" / p.name)
        records = write_pairs(f, path, output, arrays, rows)
    datasets = check_output(path, arrays, records)
    result = dict(
        scope="fixed92 scripted expert, paired snapshots only; no policy or rollout",
        source=source, frames=N, hz=25, cameras=CAMERAS, datasets=datasets,
        timing="zero-based frame i precedes action i; coverage_after follows action i",
        qpos="HDF5 state == sent_state; left then right, arm rad x6 + normalized gripper",
        qpos16="render only: measured arm rad x6 + measured fingers m x2 per arm",
        action="HDF5 action == logged command, not next state. Same ordering as qpos",
        native_target16="native_control_targets in rad and m before substep interpolation",
        pose="t_pose and pad_pose before action, xyz m + wxyz; normalized on reset",
        rgb="RGB uint8, HWC. Isaac decoded from stored lossy JPEG using XPolicyLab; "
            "source_sent_camera_sha256 hashes pre-encoding buffers, not the decoded image",
        calibration_frames_used_for_appearance=[0, 91, 253],
        verification=checks, readback_hashes_verified=len(records) * len(RGB),
        decoded_matches_sent_camera_count=sum(r["isaac_rgb_sha256"] == r["source_sent_camera_sha256"]
                                              for r in records),
        rgb_mae={c: float(np.mean([r["rgb_mae"] for r in records if r["camera"] == c]))
                 for c in CAMERAS},
        inputs_sha256=inputs, pairs_sha256=digest(path), pairs_bytes=path.stat().st_size,
        images_csv_sha256=digest(output / "images.csv"), scene_sha256=digest(output / "scene.xml"),
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        python=sys.version, mujoco=mj.__version__, h5py=h5py.__version__, numpy=np.__version__,
        cv2=cv2.__version__, mujoco_gl=os.environ.get("MUJOCO_GL"), seed=None)
    (output / "manifest.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print("completed", result["pairs_sha256"], result["rgb_mae"])


if __name__ == "__main__":
    main()
