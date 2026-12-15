"""按开发初态配对复核 PH50 的保持规则和种子对照。"""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def read_pairs(path):
    groups = {"s42_act_h2": {}, "s42_act_hold_h2": {}, "s43_act_h2": {}}
    if path.is_dir():
        for name, values in groups.items():
            if name == "s43_act_h2" and not (path / name).exists():
                continue
            for file in (path / name).glob("episode_*/result.json"):
                row = json.loads(file.read_text())
                if (row["steps"] != 100 or row["execution_horizon"] != 2 or
                        row["policy"] != name[4:-3] or row.get("temporal_ensemble")):
                    raise ValueError(f"评测协议不匹配 {file}")
                i = int(row["episode_id"])
                if i in values:
                    raise ValueError(f"重复初态 {file}")
                values[i] = row["first_success_step"], int(row["success_final"])
    else:
        with path.open(encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                i = int(row["开发初态"])
                for name, prefix in zip(groups, ("种子42_纯ACT", "种子42_加规则", "种子43_纯ACT")):
                    if i in groups[name]:
                        raise ValueError(f"重复初态 {i}")
                    step = row[prefix + "_首次抬升步"]
                    final = row.get(prefix + "_末步达标")
                    groups[name][i] = int(step) if step else None, int(final) if final else None
    if path.is_dir() and not (path / "s43_act_h2").exists():
        del groups["s43_act_h2"]
    for name, values in groups.items():
        if set(values) != set(range(100)):
            raise ValueError(f"{name} 需要完整的 100 个开发初态")
    return groups


def compare(a, b):
    if a.keys() != b.keys():
        raise ValueError("配对初态不一致")
    x = {i for i in a if a[i][0] is not None}
    y = {i for i in b if b[i][0] is not None}
    return dict(both=len(x & y), only_first=sorted(x - y), only_second=sorted(y - x),
                neither=len(a.keys() - x - y))


def analyze(path):
    groups = read_pairs(path)
    out = {}
    for name, rows in groups.items():
        steps = [s for s, _ in rows.values() if s is not None]
        ends = [v for _, v in rows.values() if v is not None]
        if any(not 1 <= s <= 100 for s in steps) or not set(ends) <= {0, 1}:
            raise ValueError(f"{name} 回合记录有误")
        out[name] = dict(n=len(rows), lifted=len(steps), mean_first=mean(steps) if steps else None,
                         final=sum(ends) if len(ends) == len(rows) else None)
    base = groups["s42_act_h2"]
    out["act_vs_hold"] = compare(base, groups["s42_act_hold_h2"])
    if "s43_act_h2" in groups:
        out["seed42_vs_43"] = compare(base, groups["s43_act_h2"])
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="异机对照_逐初态.csv 或评测父目录")
    print(json.dumps(analyze(parser.parse_args().source), indent=2))
