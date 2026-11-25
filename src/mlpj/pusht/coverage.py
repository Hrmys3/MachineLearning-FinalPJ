"""RoboDojo push_T 的世界 XY 平面目标覆盖率。

轮廓来自固定资产 visual/model 顶面三角形的并集；坐标单位为米。
分母始终是目标垫的平面投影面积。此指标不包含原生回位/抬升判定。
"""

import numpy as np
from shapely.geometry import Polygon


# Assets/Object/RoboDojo/Rigid/t/00000/object.usdz
T_OUTLINE = ((-.04, -.03), (-.04, .03), (-.02, .03), (-.02, .01),
             (.04, .01), (.04, -.01), (-.02, -.01), (-.02, -.03))
# Assets/Object/RoboDojo/Geometry/t_cushion/00000/object.usdz
PAD_OUTLINE = ((-.042, -.034), (-.042, .034), (-.022, .034), (-.022, .01),
               (.042, .01), (.042, -.01), (-.022, -.01), (-.022, -.034))


def projected_outline(outline, pose):
    """将局部轮廓按 [x,y,z,qw,qx,qy,qz] 位姿投影到世界 XY 平面。"""
    pose = np.asarray(pose, dtype=np.float64)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError("pose 必须是有限的7维 [x,y,z,qw,qx,qy,qz]")
    q = pose[3:]
    norm = np.linalg.norm(q)
    if norm < 1e-12:
        raise ValueError("四元数长度不能为零")
    w, x, y, z = q / norm
    rotation_xy = np.array((
        (1 - 2 * (y*y + z*z), 2 * (x*y - w*z)),
        (2 * (x*y + w*z), 1 - 2 * (x*x + z*z)),
    ))
    points = np.asarray(outline, dtype=np.float64) @ rotation_xy.T + pose[:2]
    polygon = Polygon(points)
    if not polygon.is_valid or polygon.area <= 0:
        raise ValueError("投影轮廓无效或面积为零")
    return polygon


def target_coverage(t_pose, pad_pose):
    """返回 T 与目标垫的投影交集面积 / 目标垫投影面积。"""
    t = projected_outline(T_OUTLINE, t_pose)
    pad = projected_outline(PAD_OUTLINE, pad_pose)
    return float(t.intersection(pad).area / pad.area)


class CoverageTracker:
    """按动作后观测累计冻结协议的覆盖率与连续保持指标。"""

    def __init__(self, initial_t_z, threshold=0.80, hold_actions=10, max_lift_m=0.01):
        self.initial_t_z = float(initial_t_z)
        self.threshold = float(threshold)
        self.hold_actions = int(hold_actions)
        self.max_lift_m = float(max_lift_m)
        self.rows = []
        if not np.isfinite(self.initial_t_z) or not 0 < self.threshold <= 1 or self.hold_actions < 1:
            raise ValueError("invalid coverage protocol")

    def observe(self, action_index, t_pose, pad_pose):
        if action_index != len(self.rows) + 1:
            raise ValueError("action indices must be consecutive and one-based")
        coverage = target_coverage(t_pose, pad_pose)
        lift_m = float(t_pose[2]) - self.initial_t_z
        eligible = coverage >= self.threshold and lift_m <= self.max_lift_m
        streak = (self.rows[-1]["eligible_streak"] if self.rows else 0) + 1 if eligible else 0
        row = {"action_index": action_index, "coverage": coverage, "lift_from_initial_m": lift_m,
               "coverage_eligible": bool(eligible), "eligible_streak": streak}
        self.rows.append(row)
        return row

    def summary(self, initial_coverage):
        first = next((r["action_index"] for r in self.rows if r["coverage_eligible"]), None)
        held = next((r["action_index"] - self.hold_actions + 1 for r in self.rows
                     if r["eligible_streak"] >= self.hold_actions), None)
        values = [float(initial_coverage)] + [r["coverage"] for r in self.rows]
        return {"coverage_initial": values[0], "coverage_max": max(values),
                "coverage_final": values[-1], "coverage_first_threshold_action": first,
                "coverage_first_sustained_action": held,
                "coverage_sustained_success": held is not None,
                "coverage_hold_status": ("sustained" if held is not None else
                                         "insufficient_window" if self.rows and self.rows[-1]["eligible_streak"] else
                                         "not_reached")}
