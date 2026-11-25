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
