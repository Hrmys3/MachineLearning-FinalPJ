"""固定 episode 划分，分别计算各标注预算下的训练集统计量。"""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from mlpj.common import paths


def save_or_verify(path: Path, expected: dict) -> None:
    """仓库已有的划分与统计量只做复核，容忍浮点归约的舍入差异。"""
    if path.exists():
        actual = json.loads(path.read_text())
        if actual.keys() != expected.keys():
            raise ValueError(f"{path} 的字段与当前数据不一致，不自动覆盖")
        for key, value in expected.items():
            if key in {"state_mean", "state_std", "action_mean", "action_std"}:
                same = (np.shape(actual[key]) == np.shape(value)
                        and np.allclose(actual[key], value, atol=1e-12, rtol=1e-12))
            else:
                same = actual[key] == value
            if not same:
                raise ValueError(f"{path} 的 {key} 与当前数据不一致，不自动覆盖")
        print("Verified existing:", path)
        return
    with path.open("x", encoding="utf-8") as stream:
        json.dump(expected, stream, indent=2)


def lift_episode_ids(root: Path) -> list[int]:
    """从多任务数据中筛出 Lift 的全局编号，排序后再固定随机划分。"""
    mapping = root / "meta/robomimic_source_episodes.jsonl"
    rows = (json.loads(line) for line in mapping.read_text().splitlines() if line.strip())
    ids = sorted(row["episode_index"] for row in rows if row["source_task_key"] == "lift")
    if len(ids) != 200 or len(set(ids)) != 200:
        raise ValueError(f"{mapping} 应包含 200 个互不重复的 Lift 编号")
    return ids


def make_splits(ids: list[int]) -> dict:
    seed = 42
    shuffled = np.random.default_rng(seed).permutation(ids).tolist()
    # 两档预算共用同一训练池的前缀，验证与保留示范不参与归一化。
    return {
        "seed": seed,
        "train_pool": shuffled[:160],
        "train_20": shuffled[:20],
        "train_50": shuffled[:50],
        "valid": shuffled[160:180],
        "heldout": shuffled[180:],
    }


def load_episodes(root: Path, ids: list[int]) -> dict[int, list[dict]]:
    episodes = {episode_id: [] for episode_id in ids}
    columns = ["episode_index", "frame_index", "task_index", "observation.state", "action"]
    for path in sorted((root / "data").rglob("*.parquet")):
        for row in pq.read_table(path, columns=columns).to_pylist():
            episode_id = row["episode_index"]
            if episode_id in episodes:
                if row["task_index"] != 0:
                    raise ValueError(f"示范 {episode_id} 的任务编号与 Lift 不符")
                episodes[episode_id].append(row)

    for episode_id, rows in episodes.items():
        if not rows:
            raise ValueError(f"缺少 Lift 示范 {episode_id} 的帧数据")
        rows.sort(key=lambda row: row["frame_index"])
    return episodes


def training_stats(episodes: dict[int, list[dict]], selected: list[int]) -> dict:
    """沿用划分中的示范顺序和帧顺序，以双精度计算真实帧统计量。"""
    rows = [row for i in selected for row in episodes[i]]
    states = np.asarray([r["observation.state"] for r in rows], dtype=np.float64)
    actions = np.asarray([r["action"] for r in rows], dtype=np.float64)
    if not np.isfinite(states).all() or not np.isfinite(actions).all():
        raise ValueError("训练帧包含非有限状态或动作")

    # 小标准差设下限，避免归一化时放大数值噪声。
    return {
        "episode_ids": selected,
        "num_frames": len(rows),
        "state_mean": states.mean(axis=0).tolist(),
        "state_std": np.maximum(states.std(axis=0), 1e-2).tolist(),
        "action_mean": actions.mean(axis=0).tolist(),
        "action_std": np.maximum(actions.std(axis=0), 1e-2).tolist(),
    }


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    root = paths.PROJECT_ROOT / "data/lift/robomimic_mt4_ph"
    output = paths.PROJECT_ROOT / "data/lift/lift_act"
    output.mkdir(parents=True, exist_ok=True)

    ids = lift_episode_ids(root)
    splits = make_splits(ids)
    save_or_verify(output / "splits.json", splits)

    episodes = load_episodes(root, ids)
    for budget in (20, 50):
        stats = training_stats(episodes, splits[f"train_{budget}"])
        save_or_verify(output / f"stats_train_{budget}.json", stats)
        print(f"train_{budget}: {budget} episodes, {stats['num_frames']} frames")

    print("valid:", len(splits["valid"]))
    print("heldout:", len(splits["heldout"]))
    print("PASS: splits and training-only statistics verified or saved.")
    print("Output:", output.resolve())


if __name__ == "__main__":
    main()
