"""固定 episode 划分，分别计算各标注预算下的训练集统计量。"""

# Resolve project-relative paths from the repository root.
import os as _project_os
from pathlib import Path as _ProjectPath
from mlpj.common.paths import PROJECT_ROOT as _PROJECT_ROOT
_project_os.chdir(_PROJECT_ROOT)

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def save_or_verify(path, expected):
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


argparse.ArgumentParser(description=__doc__).parse_args()
root = Path("data/lift/robomimic_mt4_ph")
output = Path("data/lift/lift_act")
output.mkdir(parents=True, exist_ok=True)

mapping = [
    json.loads(line)
    for line in (root / "meta/robomimic_source_episodes.jsonl")
    .read_text().splitlines()
    if line.strip()
]
ids = sorted(
    row["episode_index"]
    for row in mapping
    if row["source_task_key"] == "lift"
)
assert len(ids) == 200

rng = np.random.default_rng(42)
shuffled = rng.permutation(ids).tolist()

train_pool = shuffled[:160]
valid = shuffled[160:180]
heldout = shuffled[180:]

splits = {
    "seed": 42,
    "train_pool": train_pool,
    "train_20": train_pool[:20],
    "train_50": train_pool[:50],
    "valid": valid,
    "heldout": heldout,
}

assert set(splits["train_20"]).issubset(splits["train_50"])
assert not set(train_pool) & set(valid)
assert not set(train_pool) & set(heldout)
assert not set(valid) & set(heldout)

save_or_verify(output / "splits.json", splits)

episodes = {}
for path in sorted((root / "data").rglob("*.parquet")):
    rows = pq.read_table(
        path,
        columns=[
            "episode_index", "frame_index", "task_index",
            "observation.state", "action",
        ],
    ).to_pylist()
    for row in rows:
        if row["episode_index"] in ids:
            assert row["task_index"] == 0
            episodes.setdefault(row["episode_index"], []).append(row)

for episode_id in ids:
    episodes[episode_id].sort(key=lambda row: row["frame_index"])

for budget in (20, 50):
    selected = splits[f"train_{budget}"]
    rows = [row for i in selected for row in episodes[i]]

    states = np.asarray(
        [r["observation.state"] for r in rows], dtype=np.float64
    )
    actions = np.asarray(
        [r["action"] for r in rows], dtype=np.float64
    )
    assert np.isfinite(states).all() and np.isfinite(actions).all()

    # 小标准差设下限，避免归一化时放大数值噪声。
    stats = {
        "episode_ids": selected,
        "num_frames": len(rows),
        "state_mean": states.mean(axis=0).tolist(),
        "state_std": np.maximum(states.std(axis=0), 1e-2).tolist(),
        "action_mean": actions.mean(axis=0).tolist(),
        "action_std": np.maximum(actions.std(axis=0), 1e-2).tolist(),
    }
    path = output / f"stats_train_{budget}.json"
    save_or_verify(path, stats)
    print(f"train_{budget}: {budget} episodes, {len(rows)} frames")

print("valid:", len(valid))
print("heldout:", len(heldout))
print("PASS: splits and training-only statistics verified or saved.")
print("Output:", output.resolve())
