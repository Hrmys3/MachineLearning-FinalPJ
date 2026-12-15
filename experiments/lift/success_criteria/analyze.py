"""从同一批 Lift PH20 验证轨迹复算三种抬升判据。"""

import argparse
import csv
import json
from pathlib import Path


def score(flags):
    if len(flags) != 100 or not set(flags) <= {0, 1}:
        raise ValueError("每个回合必须有 100 个二值达标标志")
    bits = "".join(str(int(x)) for x in flags)
    return dict(any_step=any(flags), continuous_10="1" * 10 in bits, last_step=bool(flags[-1]))


def analyze(source):
    if source.is_dir():
        trajectories = {}
        for file in sorted(source.glob("episode_*/steps.csv")):
            with file.open(encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
            if [int(r["step"]) for r in rows] != list(range(1, 101)):
                raise ValueError(f"缺失或乱序的控制步 {file}")
            if any(r.get("action_source", "act") != "act" for r in rows):
                raise ValueError(f"需要纯 ACT 的轨迹 {file}")
            episode = int(file.parent.name.split("_")[-1])
            if episode in trajectories:
                raise ValueError(f"重复初态 {episode}")
            trajectories[episode] = [int(r["native_success"]) for r in rows]
    else:
        with source.open(encoding="utf-8-sig") as handle:
            rows = [r for r in csv.DictReader(handle) if r["组别"] == "V20"]
        trajectories = {int(r["初态编号"]): [int(r[f"步{i}"]) for i in range(1, 101)] for r in rows}
        if len(trajectories) != len(rows):
            raise ValueError("V20 有重复初态")
    if len(trajectories) != 20:
        raise ValueError("需要完整的 20 个 PH 验证回合")
    results = {i: score(flags) for i, flags in trajectories.items()}
    counts = {key: sum(r[key] for r in results.values()) for key in next(iter(results.values()))}
    return {"n": len(results), "counts": counts, "episodes": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=Path("outputs/lift/act_valid100"),
                        help="评测目录或 17_逐步达标标志.csv")
    print(json.dumps(analyze(parser.parse_args().source), ensure_ascii=False, indent=2))
