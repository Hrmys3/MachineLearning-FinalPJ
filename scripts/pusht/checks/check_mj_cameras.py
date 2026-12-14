"""核对双 X5 三路相机。只使用相机标定记录和专家快照，不执行策略。"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import cv2
import h5py
import mujoco as mj
import numpy as np
import yaml
from PIL import Image
from scipy.spatial.transform import Rotation

from mlpj.pusht import mj_cameras as cam
from mlpj.pusht.mj_env import PushTEnv, ROOT, CONFIG, ROBOT, native_target

DEMO = Path("data/pusht/robodojo_demos/1127bda94f17/data/RoboDojo/push_T/arx_x5/data")
DEMO_IDS = (0, 1, 79, 92, 93)
SPLIT = Path("configs/pusht/splits_v1.json")
EXPERT = Path("data/pusht/fixed_layout92_expert_v1/episode_0000000.hdf5")
LOG = Path("outputs/pusht/checks/push92_expert_aujnbr8m/replay/result.json")
UPSTREAM = Path("third_party/pusht/RoboDojo")
MESH = ROBOT.relative_to(ROOT) / "meshes"
ORDER = cam.CAMERAS
SIDES = (None, "right", "left")
SOURCE = [Path("src/mlpj/pusht/mj_cameras.py"), Path("src/mlpj/pusht/mj_env.py"),
          Path(__file__).resolve().relative_to(ROOT)]
LIMITS = {"center_mm": .25, "rotation_deg": .04, "max_projection_px": 1.2,
          "fiducial_px": 1.5, "intrinsic_px": .001}


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def stats(values):
    if len(values) == 0:
        return None
    values = np.asarray(values, float)
    if not np.isfinite(values).all():
        raise ValueError("测量值含有非有限数")
    return {"n": len(values), "mean": float(values.mean()),
            "median": float(np.median(values)), "p95": float(np.quantile(values, .95)),
            "max": float(values.max())}


def pose_matrix(x):
    matrix = np.eye(4)
    matrix[:3, 3] = x[:3]
    matrix[:3, :3] = Rotation.from_quat(np.roll(x[3:], -1)).as_matrix()
    return matrix


def camera_errors(obs, expected):
    mm = 1000 * np.linalg.norm(obs[:3, 3] - expected[:3, 3])
    deg = np.degrees(Rotation.from_matrix(obs[:3, :3].T @ expected[:3, :3]).magnitude())
    return float(mm), float(deg)


def world_points(pixels, depths, k, pose):
    # 将测试靶放到记录视锥中，不使用 MuJoCo 的外参生成靶点。
    p = np.column_stack((pixels, np.ones(len(pixels)))) @ np.linalg.inv(k).T
    p *= np.asarray(depths).reshape(-1, 1) * [1, -1, -1]
    return p @ pose[:3, :3].T + pose[:3, 3]


def check_fiducials(renderer, data, name, k, ref):
    # 三个不对称的三原色靶球仅存在于临时渲染场景，不修改物理模型和相机。
    pixels = np.array([[96, 92], [476, 128], [202, 386]])
    depth = .035
    points = world_points(pixels, [depth] * 3, k, ref)
    renderer.update_scene(data, camera=name)
    scene = renderer.scene
    for i, point in enumerate(points):
        color = np.zeros(4, np.float32)
        color[i] = color[3] = 1
        mj.mjv_initGeom(scene.geoms[scene.ngeom], mj.mjtGeom.mjGEOM_SPHERE,
                        np.full(3, 5 * depth / k[0, 0]), point,
                        np.eye(3).ravel(), color)
        scene.ngeom += 1
    rgb = renderer.render()
    errors = []
    for i, (u, v) in enumerate(pixels):
        patch = rgb[v - 14:v + 14, u - 14:u + 14]
        mask = (patch[..., i] > 128) & (np.delete(patch, i, axis=-1).max(-1) < 32)
        y, x = np.nonzero(mask)
        if len(x) < 20:
            raise ValueError(f"{name} RGB 靶 {i} 丢失，检查翻转、视场和通道顺序")
        errors.append(float(np.hypot(x.mean() + .5 - 14, y.mean() + .5 - 14)))
    return errors, rgb


def calibrate(env, renderer, directory, demos):
    import itertools
    # 三种距离的 27 个合成投影点。它们独立于桌面遮挡和颜色。
    grid = np.array(list(itertools.product([.10, .30, .60], [48, 320, 592], [48, 240, 432])))
    records, markers, fitted = [], {}, {}
    for eid, path in zip(DEMO_IDS, demos):
        with h5py.File(path) as f:
            if f["additional_info/frequency"][()] != 25:
                raise ValueError(f"{path} 的采样频率不同")
            states = f["state"]
            q = np.hstack([states[f"{side}_{part}_joint_states"][:]
                           for side in ("left", "right") for part in ("arm", "ee")])
            wrist = {side: states[f"{side}_ee_poses"][:] for side in SIDES[1:]}
            ext = {key: f[f"vision/{key}/extrinsic_matrix"][:] for key in ORDER}
            intr = {key: f[f"vision/{key}/intrinsic_matrix"][:] for key in ORDER}
            for key in ORDER:
                if ext[key].shape != (len(q), 4, 4):
                    raise ValueError(f"{key} 帧数与示范不匹配")
            for i, state in enumerate(q):
                env.reset(native_target(state))
                for side, key in zip(SIDES, ORDER):
                    k, ref = intr[key], ext[key][i]
                    mount = np.linalg.solve(pose_matrix(wrist[side][i]), ref) if side else ref
                    if eid == 0 and i == 0:
                        fitted[key] = {"camera_to_parent": mount.tolist(), "K": k.tolist()}
                        err, image = check_fiducials(renderer, env.data, key, k, ref)
                        markers[key] = err
                        Image.fromarray(image).save(directory / f"{key}_fiducials.png")
                    # 以实际编译的 fovy 恢复 K，避免只比较同一套元数据。
                    fovy = env.model.camera(key).fovy[0]
                    focal = cam.HEIGHT / (2 * np.tan(np.deg2rad(fovy) / 2))
                    k_mj = np.array([[focal, 0., 320.], [0., focal, 240.], [0., 0., 1.]])
                    pose = cam.camera_matrix(env.data, key)
                    center, angle = camera_errors(pose, ref)
                    hand, hand_rot = camera_errors(mount, np.array(fitted[key]["camera_to_parent"]))
                    pts = world_points(grid[:, 1:], grid[:, 0], k, ref)
                    uv, _ = cam.project(pts, pose, k_mj)
                    err = np.linalg.norm(uv - grid[:, 1:], axis=1)
                    records.append(dict(episode=eid, frame=i, camera=key,
                                        intrinsic_px=float(abs(k_mj - k).max()),
                                        center_mm=center, rotation_deg=angle, hand_eye_mm=hand,
                                        hand_eye_deg=hand_rot, max_projection_px=float(err.max())))
    with (directory / "per_camera_frame.csv").open("x", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    metrics = {}
    for key in ORDER:
        # 单列用于标定的首帧，其余帧只用于检查。
        other = [r for r in records if r["camera"] == key and (r["episode"], r["frame"]) != (0, 0)]
        metrics[key] = {name: stats([r[name] for r in other]) for name in list(records[0])[3:]}
        metrics[key]["fiducial_px"] = stats(markers[key])
    (directory / "calibration.json").write_text(json.dumps(fitted, indent=2))
    return metrics


def red(rgb):
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    return (r > 185) & (r - g > 65) & (r - b > 32)


def compare(a, b):
    # 这是颜色诊断，不等价于 T 真值掩膜；全黑或遮挡画面不补作满分。
    am, bm = red(a), red(b)
    union = int(np.count_nonzero(am | bm))
    common = int(np.count_nonzero(am & bm))
    return dict(rgb_mae=float(np.abs(a.astype(np.int16) - b).mean()),
                red_source=int(am.sum()), red_render=int(bm.sum()),
                red_common=common, red_union=union,
                red_iou=common / union if union >= 32 else None)


def montage(reference, candidate, index):
    rows = []
    for title, views in (("Isaac Sim   /   fixed92 expert", reference),
                         ("MuJoCo   /   matched joint and object poses", candidate)):
        strip = np.full((36, 1440, 3), (24, 31, 41), dtype=np.uint8)
        for j, label in enumerate(("HEAD", "RIGHT WRIST", "LEFT WRIST")):
            cv2.putText(strip, label, (j * 480 + 12, 24), cv2.FONT_HERSHEY_SIMPLEX, .53,
                        (136, 220, 207), 1, cv2.LINE_AA)
        cv2.putText(strip, title, (89, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    .5, (235, 240, 245), 1, cv2.LINE_AA)
        cv2.putText(strip, f"Frame {index:03d}    /    {index / 25:.2f} s", (1190, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, .49, (235, 240, 245), 1, cv2.LINE_AA)
        rows.extend([strip, np.hstack([cv2.resize(views[key], (480, 360), interpolation=cv2.INTER_AREA)
                                       for key in ORDER])])
    return np.vstack(rows)


@contextmanager
def movie(path):
    encoder = subprocess.Popen([
        "ffmpeg", "-nostdin", "-loglevel", "error", "-n", "-f", "rawvideo",
        "-pix_fmt", "rgb24", "-s", "1440x792", "-framerate", "25", "-i", "pipe:0",
        "-an", "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p", "-preset", "veryfast",
        "-crf", "17", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
    try:
        yield encoder.stdin
    finally:
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("视频编码失败")


def paired(env, renderer, directory):
    sys.path.insert(0, str(UPSTREAM.resolve()))
    from XPolicyLab.utils.process_data import decode_image_bit
    frames = json.loads(LOG.read_text())["steps"]
    errors = []
    with h5py.File(EXPERT) as f:
        if (len(frames) != 373 or f["additional_info/frequency"][()] != 25 or
                any(len(f[f"vision/{k}/colors"]) != len(frames) for k in ORDER)):
            raise ValueError("fixed92 帧数或频率不符")
        # HDF5 图像及机器人状态取动作前，diagnostics 在动作后。
        for side in ("left", "right"):
            np.testing.assert_allclose(f[f"state/{side}_arm_joint_states"][:],
                                       [s["before"]["robots"][side + "_arm"]["arm"] for s in frames],
                                       rtol=0, atol=1e-8)
        for obj in ("t", "target_t"):
            np.testing.assert_allclose(f[f"diagnostics/{obj}_after"][:],
                                       [s["after"]["objects"][obj] for s in frames], rtol=0, atol=1e-8)
        encoded = {key: f[f"vision/{key}/colors"] for key in ORDER}
        with movie(directory / "paired.mp4") as output:
            for index, step in enumerate(frames):
                before = step["before"]
                joints = np.concatenate([before["robots"][side][part]
                                         for side in ("left_arm", "right_arm")
                                         for part in ("arm", "gripper")])
                env.reset(joints, before["objects"]["t"], before["objects"]["target_t"])
                simulated = cam.render_rgb(renderer, env.data)
                original = {k: decode_image_bit(encoded[k][index]) for k in ORDER}
                for k in ORDER:
                    if original[k].shape != simulated[k].shape or original[k].dtype != np.uint8:
                        raise ValueError(f"{k} 图像格式不匹配")
                    errors.append(dict(frame=index, camera=k, **compare(original[k], simulated[k])))
                pair = montage(original, simulated, index)
                output.write(pair.tobytes())
                if index in (0, 91, 253, 372):
                    Image.fromarray(pair).save(directory / f"paired_{index:03d}.png")
                if index % 50 == 0:
                    print(f"paired {index + 1}/{len(frames)}", flush=True)
    with (directory / "per_rgb_pair.csv").open("x", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(errors[0]))
        writer.writeheader()
        writer.writerows(errors)
    summary = {}
    for key in ORDER:
        rows = [r for r in errors if r["camera"] == key]
        union = sum(r["red_union"] for r in rows)
        summary[key] = dict(rgb_mae=stats([r["rgb_mae"] for r in rows]),
                            red_iou=stats([r["red_iou"] for r in rows if r["red_iou"] is not None]),
                            red_iou_all_pixels=(sum(r["red_common"] for r in rows) / union
                                                if union else None))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="新的相机结果目录")
    args = parser.parse_args()
    if Path.cwd() != ROOT:
        parser.error("请从仓库根目录执行")
    if not set(DEMO_IDS).issubset(json.loads(SPLIT.read_text())["train50"]):
        parser.error("相机检查只能读取已指定的训练池示范")
    demos = [DEMO / f"episode_{n:07d}.hdf5" for n in DEMO_IDS]
    inputs = [*demos, EXPERT, LOG, SPLIT, cam.WOOD, ROBOT.relative_to(ROOT) / "X5A.urdf",
              *sorted(MESH.glob("*.STL")), CONFIG.relative_to(ROOT),
              UPSTREAM / "XPolicyLab/utils/process_data.py",
              cam.WOOD.parents[2] / "Eval_Layout/RoboDojo/arx_x5/0/push_T_5.json"]
    if not shutil.which("ffmpeg"):
        parser.error("需要 ffmpeg 编码成对视频")
    if args.output.exists():
        parser.error("请使用新的输出目录")
    hashes = {str(p): file_hash(p) for p in inputs}
    # 与 HANDOFF_PUSHT 及 fixed_layout92_act_v1/train.py 记录的专家轨迹哈希一致。
    if hashes[str(EXPERT)] != "ffa4a476d3b5996c555ff511a7ac9aa362b0639f2a23a936c87a666c5b9a158c":
        raise ValueError("专家文件与原始清单不匹配")
    cv2.setNumThreads(1)
    out = args.output
    out.mkdir(parents=True)
    params = dict(
        scope="camera calibration and paired expert snapshots only; no policy or dynamics rollout",
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        source_sha256={str(p): file_hash(p) for p in SOURCE}, inputs_sha256=hashes,
        calibration_episode=0, calibration_frame=0, check_episodes=list(DEMO_IDS),
        image_pair_source="fixed92 expert before each action, 373 frames", order=list(ORDER),
        limits=LIMITS, python=sys.version, mujoco=mj.__version__, numpy=np.__version__,
        cv2=cv2.__version__, mujoco_gl=os.environ.get("MUJOCO_GL"), seed=None,
        policy=None, train=False, video_fps=25, resolution=[640, 480])
    (out / "parameters.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
    (out / "sources").mkdir()
    for src in SOURCE + [CONFIG]:
        shutil.copy2(src, out / "sources" / src.name)
    env = PushTEnv(5, cameras=True)
    (out / "scene.xml").write_text(env.xml)
    with mj.Renderer(env.model, height=cam.HEIGHT, width=cam.WIDTH) as renderer:
        geometry = calibrate(env, renderer, out, demos)
        passed = all(g[k]["max"] <= limit for g in geometry.values() for k, limit in LIMITS.items())
        outcome = dict(geometry=geometry, geometry_passed=passed)
        (out / "geometry.json").write_text(json.dumps(outcome, indent=2))
        print("geometry", passed, json.dumps(geometry), flush=True)
        outcome["appearance"] = paired(env, renderer, out)
    (out / "summary.json").write_text(json.dumps(outcome, indent=2))
    print(json.dumps(outcome["appearance"]), flush=True)
    if not passed:
        raise SystemExit("相机几何校验未达标，已保留完整明细")


if __name__ == "__main__":
    main()
