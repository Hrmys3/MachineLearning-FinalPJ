"""复核同一 PH50 模型在六档执行长度下的纯 ACT 抬升表现。"""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

HORIZONS = (1, 2, 3, 5, 7, 10)


def observations(path):
    if path.is_dir():
        for h in HORIZONS:
            for file in (path / f"s42_act_h{h}").glob("episode_*/result.json"):
                row = json.loads(file.read_text())
                if (row["steps"] != 100 or row["execution_horizon"] != h or
                        row["policy"] != "act" or row.get("temporal_ensemble")):
                    raise ValueError(f"评测协议不匹配 {file}")
                yield h, int(row["episode_id"]), row["first_success_step"], int(row["success_any"])
    else:
        with path.open(encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                if (row["训练种子"], row["示范数"], row["策略"]) != ("42", "50", "纯ACT"):
                    raise ValueError("混入其他模型或保持规则")
                step = row["首次达标步"]
                yield int(row["执行长度H"]), int(row["开发初态"]), int(step) if step else None, int(row["任意达标"])


def analyze(path):
    groups = {h: {} for h in HORIZONS}
    for h, i, step, success in observations(path):
        if h not in groups or i in groups[h]:
            raise ValueError(f"未知执行长度或重复初态 H={h}, id={i}")
        if success != int(step is not None) or (step is not None and not 1 <= step <= 100):
            raise ValueError(f"首次达标记录不完整 H={h}, id={i}")
        groups[h][i] = step
    out = {}
    for h, rows in groups.items():
        if set(rows) != set(range(100)):
            raise ValueError(f"H={h} 需要完整的 100 个开发初态")
        ok = [s for s in rows.values() if s is not None]
        out[h] = dict(n=len(rows), success=len(ok), mean_first=mean(ok) if ok else None,
                      median_first=median(ok) if ok else None,
                      failures=sorted(i for i, s in rows.items() if s is None))
    a, b = (set(out[h]["failures"]) for h in (2, 10))
    out["H2_to_H10"] = {"gained": sorted(a - b), "lost": sorted(b - a)}
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="补图2_六档执行长度逐回合.csv 或评测父目录")
    print(json.dumps(analyze(parser.parse_args().source), indent=2))
