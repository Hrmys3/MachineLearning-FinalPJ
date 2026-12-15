"""原实验的冻结绑定、采样顺序和开发布局清单。只依赖 NumPy。"""

import hashlib
from io import BytesIO
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/pusht/teacher_replay"
OUTPUT = ROOT / "outputs/pusht/teacher_replay"
ROBO = Path(os.environ.get("PUSHT_ROBODOJO_ROOT", ROOT / "third_party/pusht/RoboDojo")).resolve()
SPEC = json.loads(Path(__file__).with_name("protocol.json").read_text())
MODELS = SPEC["models"]
TEACHERS = {row["layout"]: row for row in SPEC["teacher"]}
OFFICIAL = SPEC["official"]
FIELDS = tuple(f"{arm}_{part}_joint_state" for arm in ("left", "right") for part in ("arm", "ee"))
LAYOUTS = (*TEACHERS, 1, 3, 8)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify(path, digest):
    if sha256(path) != digest:
        raise ValueError(f"SHA-256 不匹配 {path}")


def checkpoint(model, root, *, retrained=False):
    """只核对字节与元数据。指定自行训练的模型时，以相应节点的记录为准。"""
    binding = MODELS[model]
    folder = root / binding["directory"]
    result = json.loads((folder / "result.json").read_text())
    if not result["ok"] or result.get("update", binding["update"]) != binding["update"]:
        raise ValueError(f"节点记录不匹配 {folder}")
    if retrained and (result["model"] != model or result["update"] != binding["update"]):
        raise ValueError(f"模型不匹配 {folder}")
    hashes = result if retrained else binding
    for name, key in (("policy_last.ckpt", "checkpoint"), ("dataset_stats.pkl", "stats"),
                      ("parameters.yaml", "parameters")):
        verify(folder / name, hashes[f"{key}_sha256"])
    if hashes["checkpoint_sha256"] != result["checkpoint_sha256"]:
        raise ValueError(f"节点摘要不匹配 {folder}")
    return folder


def teacher_data(directory, layout):
    """检查原始导出、发送目标和同一时刻的观测，保留原始 float64 精度。"""
    record = TEACHERS[layout]
    path = directory / record["npz"]
    verify(path, record["npz_sha256"])
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data["synchronized__" + key] for key in
                  ("qpos_before", "sent_target", "qpos_after", "t_pose_before", "target_t_pose_before")}
        if data["additional_info__frequency"].item() != 25:
            raise ValueError("需要 25 Hz 教师轨迹")
        for key, arr in arrays.items():
            shape = (record["frames"], 7 if "pose" in key else 14)
            if arr.shape != shape or not np.isfinite(arr).all():
                raise ValueError(f"无效字段 {key}")
        for group, key in (("state", "qpos_before"), ("action", "sent_target")):
            packed = np.concatenate([data[f"{group}__{field}s"] for field in FIELDS], axis=1)
            if not np.array_equal(packed, arrays[key]):
                raise ValueError(f"{group} 与 {key} 不同步")
    return arrays


def draw_order(points, updates, batch):
    """03g/03i 逐轮无放回采样，最后一轮只取需要的前缀。"""
    samples = np.asarray(points, dtype=np.int32)
    count = updates * batch
    rng = np.random.default_rng(0)
    rounds = (count + len(samples) - 1) // len(samples)
    perm = np.concatenate([rng.permutation(len(samples)) for _ in range(rounds)])[:count]
    return samples[perm].reshape(updates, batch, 2)


def fixed_order(early):
    """03f 每四次更新中随机选一个位置增强前十帧，其余位置共享均匀序列。"""
    uniform = draw_order([(0, t) for t in range(373)], 20000, 1)
    if not early:
        return uniform
    slots = np.random.default_rng(101).integers(0, 4, 5000) + 4 * np.arange(5000)
    rng = np.random.default_rng(102)
    result = np.empty_like(uniform)
    result[slots, 0, 0] = 0
    result[slots, 0, 1] = np.concatenate([rng.permutation(10) for _ in range(500)])
    result[np.delete(np.arange(20000), slots)] = uniform[:15000]
    return result


def teacher_order():
    points = [(e, t) for e, row in TEACHERS.items() for t in range(row["frames"])]
    order = draw_order(points, round(54.5 * len(points) / 8), 8)
    buf = BytesIO()
    np.save(buf, order)
    if hashlib.sha256(buf.getvalue()).hexdigest() != SPEC["sampling_sha256"]:
        raise ValueError("03i 采样次序与原实验不一致")
    return order


def plan():
    """03j 的 H=50 和最终节点均复用 A，重放共三轮。"""
    jobs = []
    for group, model, steps in (("03i", "G6", 600), ("03j-A", "G6", 1000), ("03j-D", "G5", 1000)):
        for layout in LAYOUTS:
            jobs.append(dict(group=group, model=model, layout=layout, steps=steps, horizon=50))
    for horizon in (1, 5, 10):
        jobs.append(dict(group="03j-B", model="G6", layout=5, steps=1000, horizon=horizon))
    return jobs
