"""Offline diagnostics only. Read the measured poses after a complete episode."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from controller import world


def report(a):
    if not a:
        return dict(n=0)
    return dict(n=len(a), mean_mm=float(np.mean(a)), p95_mm=float(np.percentile(a, 95)),
                max_mm=float(np.max(a)))


def analyze(root):
    config = json.loads((root / "config.json").read_text())
    result = json.loads((root / "result.json").read_text())
    decisions = [json.loads(line) for line in (root / "decisions.jsonl").read_text().splitlines()]
    states = [json.loads(line) for line in (root / "states.jsonl").read_text().splitlines()]
    if len(states) != config["steps"]+1 or len(decisions)+1 != len(states):
        raise ValueError(f"Missing states or actions in {root}")
    m = mj.MjModel.from_binary_path(str(root / "model.mjb"))
    q = np.array([s["sim_state"][1:m.nq+1] for s in states])
    centers = np.zeros((len(q), 3, 2))
    blocks = np.zeros_like(centers)
    for j in range(3):
        centers[:, j] = m.body(f"receiver{j}").pos[:2]
        centers[:, j, 0] += q[:, m.joint(f"rail{j}").qposadr[0]]
        index = m.joint(f"block{j}_free").qposadr[0]
        blocks[:, j] = q[:, index:index+2]

    def error(a, b):
        return float(np.linalg.norm(a-b)*1000)

    plates, picks, forecasts, stale, releases, misses = [], [], [], [], [], []
    last_seen = [None]*3
    attempts, events = [], []
    phase = None
    for t, d in enumerate(decisions):
        target = d["target"]
        if t % 2 == 0:
            for i, pixel in enumerate(d["bins_px"]):
                if pixel is not None:
                    last_seen[i] = world(pixel)
                    plates.append(error(last_seen[i], centers[t, i]))
        if d["reason"]:
            events.append([t, target, d["reason"]])
        if d["phase"] != phase:
            phase = d["phase"]
            if phase == "descend":
                attempts.append(target)
                picks.append(error(d["goal"][:2], blocks[t, target]))
            if phase == "release":
                releases.append(dict(step=t, color=target, gap_ms=None))
        if phase in ("carry", "track", "release") and t+4 < len(q):
            # Controller leads the present by 160 ms. Compare against the position
            # interpolated from adjacent control states at 150 and 200 ms.
            truth = .8*centers[t+3, target] + .2*centers[t+4, target]
            forecasts.append(error(d["goal"][:2], truth))
            stale.append(error(last_seen[target], truth))
    for r in releases:
        b = result["blocks"][r["color"]]
        if b["floor"] and b["entry"] and b["floor"]["time_s"] > r["step"]/20:
            r["gap_ms"] = round(1000*(b["floor"]["time_s"]-r["step"]/20))
    for i, b in enumerate(result["blocks"]):
        if b["wrong_box"] or not b["entry"]:
            misses.append(i)
    return dict(directory=str(root), seed=config["seed"], policy=config["policy"],
                camera_offset_m=config["camera_offset_m"], success=result["success"],
                lifted=result["lifted"], landed=result["landed"], final=result["final_in_bin"],
                retained_s=result["terminal_retained_s"], collision_ticks=result["collision_ticks"],
                attempts=attempts, events=events, invalid_or_absent_entries=misses, releases=releases,
                bin_observations=report(plates), bin_opportunities=3*len(decisions[::2]),
                pick_error_mm=picks, aim_error=report(forecasts), stale_pixel_error=report(stale))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = [analyze(path) for path in args.episodes]
    with args.output.open("x") as out:
        json.dump(results, out, indent=2, allow_nan=False)
    for r in results:
        print(r["directory"], r["success"], r["final"], r["attempts"], r["events"])
