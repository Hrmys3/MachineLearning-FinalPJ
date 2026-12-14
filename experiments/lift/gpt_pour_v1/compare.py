"""Build a self-contained physical-time viewer for two matched MovingPour trials."""
import argparse
import csv
import json
from pathlib import Path


def load(root):
    result = json.loads((root / "result.json").read_text())
    floor_ticks = [b["floor"]["tick"] for b in result["balls"]]
    if len(floor_ticks) != 3:
        raise ValueError("Expected a floor contact for each of three balls")
    rows = []
    with (root / "trace.csv").open() as stream:
        for i, row in enumerate(csv.DictReader(stream)):
            if (int(row["tick"]), int(row["ball"])) != (i//3 + 1, i % 3):
                raise ValueError("Nonconsecutive physics trace")
            if not i % 3:
                rows.append([])
            rows[-1].append([round(float(row[k]), 4) for k in
                             ("dx_mm", "dy_mm", "table_gap_mm", "floor_touch", "table_touch")])
    if len(rows) != result["ticks"]:
        raise ValueError("Incomplete physics trace")
    return rows, floor_ticks


def compare(first, second, output):
    for name in ("model.mjb", "initial.npy", "source/score.py"):
        if (first / name).read_bytes() != (second / name).read_bytes():
            raise ValueError(f"Different {name} across trials")
    data = [load(root) for root in (first, second)]
    hits = [tick for _, times in data for tick in times]
    start, end = max(1, min(hits)-40), min(max(hits)+80, *(len(rows) for rows, _ in data))
    series = [dict(rows=rows[start-1:end], hits=[t-start for t in times]) for rows, times in data]
    template = Path(__file__).with_name("compare.html").read_text()
    with output.open("x") as stream:
        stream.write(template.replace("__DATA__", json.dumps(dict(start=start, series=series), allow_nan=False)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compare(args.first, args.second, args.output)
