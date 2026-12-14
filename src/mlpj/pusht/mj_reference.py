"""双 X5 动作回放所需的 Isaac 参考轨迹。约定 q[i] 是下发 actions[i] 前的状态。"""

from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
# 教师包的原始实发命令。哈希基于行优先、小端 float64 的 N×14 数组。
_TEACHERS = {
    "04": (843, "77152da5bd11d7baad59b2f9a0f0b68268a9205b51199814d5430822679f9af6"),
    "05": (460, "5caa0649a7119b8aedae9f57bc1a50f657ba11f00449329512f1cf567bf5e602"),
    "09": (667, "c0bbc542525a2b58f0e4a5ddd7af51572deef0168fb20ce275c564c126bb346f"),
}
_LOGS = {
    "first05": (156, 5, "eval/local_first_push_v1/off/client/result.json"),
    "fixed92": (373, 0, "checks/push92_expert_aujnbr8m/replay/result.json"),
    "negative00": (600, 0, "eval/train50_best_layout0_v1/client/result.json"),
}
_KEYS = tuple(f"{side}_{part}_joint_state" for side in ("left", "right") for part in ("arm", "ee"))


@dataclass(frozen=True)
class Reference:
    """q/t/pad 含初态及每步末态，coverage 仅含每步末态。位姿为 xyz + wxyz。"""

    actions: np.ndarray
    q: np.ndarray
    t: np.ndarray
    pad: np.ndarray
    coverage: np.ndarray
    metadata: dict


def _matrix(values, shape, key):
    a = np.asarray(values, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"{key} 需要形状为 {shape} 的有限数值")
    return a


def _expand(q14):
    """将每臂的归一化夹爪命令转为双指目标，不能用于推断夹爪实测误差。"""
    q16 = q14[:, [0, 1, 2, 3, 4, 5, 6, 6, 7, 8, 9, 10, 11, 12, 13, 13]]
    q16[:, [6, 7, 14, 15]] = np.clip(q16[:, [6, 7, 14, 15]], 0, 1) * .054 - .010
    return q16


def _teacher(f, n):
    if f["additional_info__frequency"].item() != 25:
        raise ValueError("教师记录频率应为 25 Hz")
    times = _matrix(f["synchronized__simulation_time_before_after_s"], (n, 2), "time")
    edges = np.arange(n + 1) / 25
    if not np.allclose(times, np.column_stack((edges[:-1], edges[1:])), rtol=0, atol=1e-7):
        raise ValueError("仿真时间未按 25 Hz 对齐")

    def states(key, width):
        before, after = (_matrix(f[f"synchronized__{key}_{when}"], (n, width), key)
                         for when in ("before", "after"))
        if not np.array_equal(before[1:], after[:-1]):
            raise ValueError(f"{key} 相邻动作的末态、初态不一致")
        return np.concatenate((before[:1], after))

    q14 = states("qpos", 14)
    actions = _matrix(f["synchronized__sent_target"], (n, 14), "sent_target")
    for group, expected in (("state", q14[:-1]), ("action", actions)):
        packed = np.concatenate([f[f"{group}__{key}s"] for key in _KEYS], axis=1)
        if not np.array_equal(packed, expected):
            raise ValueError(f"{group} 与同步字段不同步")
    if ((q14[:, [6, 13]] < 0) | (q14[:, [6, 13]] > 1)).any():
        raise ValueError("教师夹爪状态未按 [0, 1] 归一化")
    return (actions, _expand(q14), states("t_pose", 7), states("target_t_pose", 7),
            _matrix(f["synchronized__coverage_after"], (n,), "coverage"))


def _archive(archive, n, layout_id):
    rows = archive["steps"]
    if (len(rows) != n or archive["layout_id"] != layout_id or archive["completed_actions"] != n
            or archive["total_physical_steps"] != n * 10):
        raise ValueError("布局或完成步数与历史轨迹不一致")
    snapshots = [rows[0]["before"]]
    for i, row in enumerate(rows, 1):
        if (row["action_index"] != i or not row["completed"] or row["before"] != snapshots[-1]
                or row["coverage"]["action_index"] != i or row["dt"] != .004
                or row["collect_interval"] != 10):
            raise ValueError(f"第 {i} 步的物理时间或前后状态未对齐")
        snapshots.append(row["after"])

    actions = _matrix([[v for key in _KEYS for v in row["action"][key]] for row in rows],
                      (n, 14), "action")
    targets = _matrix([[v for key in _KEYS for v in row["native_control_targets"][key]["position"]]
                       for row in rows], (n, 16), "native_control_targets")
    if not np.allclose(_expand(actions), targets, rtol=0, atol=1e-7):
        raise ValueError("原始动作与记录的原生目标不一致")
    q = _matrix([[v for arm in ("left_arm", "right_arm") for part in ("arm", "gripper")
                  for v in s["robots"][arm][part]] for s in snapshots], (n + 1, 16), "q")
    t, pad = (_matrix([s["objects"][key] for s in snapshots], (n + 1, 7), key)
              for key in ("t", "target_t"))
    coverage = _matrix([r["coverage"]["coverage"] for r in rows], (n,), "coverage")
    return actions, q, t, pad, coverage


def load_reference(name: str) -> Reference:
    """仅加载开发诊断来源，不自动发现其他布局或读取模型权重。"""
    if name in _TEACHERS:
        n, expected = _TEACHERS[name]
        path = ROOT / "data/pusht/teacher_commands" / f"layout_{name}__episode_0000000.npz"
        content = path.read_bytes()
        with np.load(io.BytesIO(content), allow_pickle=False) as f:
            arrays = _teacher(f, n)
        layout_id = int(name)
    elif name in _LOGS:
        n, layout_id, relative = _LOGS[name]
        path = ROOT / "outputs/pusht" / relative
        content = path.read_bytes()
        arrays = _archive(json.loads(content), n, layout_id)
    else:
        raise ValueError(f"未支持的参考轨迹 {name!r}")

    actions, q, t, pad, coverage = arrays
    command_hash = hashlib.sha256(actions.astype("<f8", copy=False).tobytes()).hexdigest()
    if name in _TEACHERS and command_hash != expected:
        raise ValueError(f"{name} 教师命令 SHA256 不匹配")
    for key, pose in (("t", t), ("pad", pad)):
        if not np.allclose(np.linalg.norm(pose[:, 3:], axis=1), 1, rtol=0, atol=1e-5):
            raise ValueError(f"{key} 四元数未归一化")
    if ((coverage < 0) | (coverage > 1)).any():
        raise ValueError("覆盖率超出 [0, 1]")

    metadata = {
        "name": name,
        "layout_id": None if name == "fixed92" else layout_id,
        "layout_origin": "reconstructed episode 92" if name == "fixed92" else "RoboDojo dev",
        "source": path.relative_to(ROOT).as_posix(),
        "source_sha256": hashlib.sha256(content).hexdigest(),
        "command_sha256": command_hash,
        "command_encoding": "C-order float64 little-endian",
        "steps": n, "hz": 25, "pose": "xyz (m), wxyz",
        "action_source": "action" if name in _LOGS else "synchronized__sent_target",
        "action_order": "[left arm rad x6, left g, right arm rad x6, right g]",
        "gripper_mapping": "finger target (m) = 0.054 * clip(g, 0, 1) - 0.010",
        "gripper_measured": name in _LOGS,
        "qpos": ("each arm: 6 measured rad + 2 measured finger positions (m)" if name in _LOGS else
                 "each arm: 6 measured rad + 2 duplicated finger target proxies (m), not measured"),
    }
    return Reference(actions, q, t, pad, coverage, metadata)
