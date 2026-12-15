"""复算跨物体的首次抬升步数与高度、保持时长敏感性。"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from mlpj.lift.eval.lift_protocol import FirstLiftMetric

SHAPES = ("box", "cylinder", "sphere")
HEIGHTS = (3, 4, 5, 6)
DEFAULT = Path("data/lift/height_sensitivity/height.npz")


def read_runs(source):
    z = np.empty((3, 100, 100))
    native = np.empty(z.shape, dtype=bool)
    act = np.empty_like(native)
    for i, name in enumerate(SHAPES):
        for episode in range(100):
            path = source / name / f"episode_{episode:04d}" / "steps.csv"
            with path.open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            if [int(r["step"]) for r in rows] != list(range(1, 101)):
                raise ValueError(f"控制步缺失或顺序错误 {path}")
            if any(r["action_source"] not in ("act", "hold_rule") or
                   r["native_success"] not in ("0", "1") for r in rows):
                raise ValueError(f"未知控制源或达标标志 {path}")
            z[i, episode] = [float(r["cube_z_after"]) for r in rows]
            native[i, episode] = [r["native_success"] == "1" for r in rows]
            act[i, episode] = [r["action_source"] == "act" for r in rows]
    return z, native, act


def calibrate(z, native):
    """原生成功为 z > table_z + 0.04，从分离区间的中点估计桌面高度。"""
    if not np.isfinite(z).all() or not native.any() or native.all():
        raise ValueError("校准需要有限高度以及两类原生标志")
    lower = z[~native].max()
    upper = z[native].min()
    if lower >= upper:
        raise ValueError("原生达标记录不存在一致高度阈值")
    return float((lower + upper) / 2 - 0.04)


def rescored(z, native, act):
    if any(a.shape != (3, 100, 100) for a in (z, native, act)):
        raise ValueError("需要三种物体各 100 个初态、每轮 100 步")
    if native.dtype != bool or act.dtype != bool:
        raise ValueError("达标标志与 ACT 掩码须为布尔数组")
    first = np.zeros((4, 3, 100), dtype=int)
    grid = []
    for i, name in enumerate(SHAPES):
        table = calibrate(z[i], native[i])
        for h, cm in enumerate(HEIGHTS):
            above = z[i] > table + cm / 100
            if cm == 4 and not np.array_equal(above, native[i]):
                raise ValueError("校准未复原原生指标")
            # 论文首次抬升只取 ACT 控制步，规则接管后的高度仍计入整轮保持。
            valid = above & act[i]
            first[h, i] = np.where(valid.any(axis=1), valid.argmax(axis=1) + 1, 0)
            stable = np.lib.stride_tricks.sliding_window_view(above, 10, axis=1).all(axis=2).any(axis=1)
            for seconds in (0, 0.5, 1, 2):
                statuses = Counter()
                for flags in above:
                    # 0 秒表示不追加保持要求，仍需连续 10 步确认。
                    metric = FirstLiftMetric(10, max(seconds, 0.5))
                    for bit in flags:
                        metric.update(bit)
                    statuses[metric.result()["first_lift_hold_status"]] += 1
                grid.append(dict(shape=name, table_z=table, cm=cm, hold_s=seconds, n=len(above),
                                 any_step=int(above.any(axis=1).sum()), stable10=int(stable.sum()),
                                 final=int(above[:, -1].sum()), hold_count=statuses["success"],
                                 status=dict(statuses)))
    return first, grid


def from_csv(source):
    first = np.full((4, 3, 100), -1, dtype=int)
    with source.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            h = HEIGHTS.index(int(row["高度阈值cm"]))
            i = int(row["开发初态"])
            if not 0 <= i < 100 or first[h, 0, i] != -1:
                raise ValueError(f"重复或越界的初态 {i}")
            first[h, :, i] = [int(row[name + "首次抬升步"] or 0) for name in ("方块", "圆柱", "球")]
    if first.min() < 0 or first.max() > 100:
        raise ValueError("缺失初态或步数越界")
    return first


def summarize(first):
    result = []
    for cm, steps in zip(HEIGHTS, first):
        common = (steps > 0).all(axis=0)
        means = {name: float(a[a > 0].mean()) if a.any() else None for name, a in zip(SHAPES, steps)}
        extra = {name: float((a[common] - steps[0, common]).mean()) if common.any() else None
                 for name, a in zip(SHAPES[1:], steps[1:])}
        result.append(dict(cm=cm, successes=(steps > 0).sum(axis=1).tolist(),
                           mean_first=means, common=int(common.sum()), extra_vs_box=extra))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=DEFAULT,
                        help="height.npz、三类物体评测父目录或阈值复核_逐初态.csv")
    src = parser.parse_args().source
    if src.suffix == ".csv":
        first, grid = from_csv(src), None
    elif src.suffix == ".npz":
        with np.load(src, allow_pickle=False) as data:
            first, grid = rescored(data["cube_z_after"], data["native_success"], data["act"])
    else:
        first, grid = rescored(*read_runs(src))
    print(json.dumps(dict(first_lift=summarize(first), sensitivity=grid), indent=2))
