"""Create a local step viewer next to a PotCarry episode's frames and logs."""
import argparse
import csv
import json
from pathlib import Path


def review(root):
    with (root / "steps.csv").open() as stream:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(stream)]
    result = json.loads((root / "result.json").read_text())
    if len(rows) != result["steps"] + 1:
        raise ValueError("Incomplete step log")
    markers = []
    for name, predicate in (
        ("双臂夹紧", lambda r: r["a_grasp"] and r["b_grasp"]),
        ("高位搬运", lambda r: r["high"]),
        ("障碍中线", lambda r: r["dx_mm"] >= 125),
        ("目标上方", lambda r: r["goal_error_mm"] <= 10 and r["high"]),
        ("落桌松手", lambda r: r["placed"]),
    ):
        step = next((i for i, r in enumerate(rows) if predicate(r)), None)
        if step is not None:
            markers.append([step, name])
    markers.append([len(rows)-1, "末步"])
    template = Path(__file__).with_name("review.html").read_text()
    data = json.dumps(dict(rows=rows, result=result, markers=markers), allow_nan=False)
    with (root / "review.html").open("x") as out:
        out.write(template.replace("__DATA__", data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    review(parser.parse_args().episode)
