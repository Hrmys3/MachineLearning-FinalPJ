"""Recount the 20 published paths and replay planning decisions on their logged inputs (CPU)."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from mlpj.pusht.coverage import CoverageTracker

CHECKS = Path("outputs/pusht/checks")
OLD = CHECKS / "diverse_1000_20_v1/summary.json"
NEW = CHECKS / "diverse_1500_v1"
BANK = Path("outputs/pusht/train/multilayout_diverse_v1/head.npz")


def read(path):
    return json.loads(path.read_text())


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def rotation(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def planar(p):
    x, y, _, w, i, j, k = p
    return np.array([x, y, np.arctan2(2*(w*k+i*j), 1-2*(j*j+k*k))])


def home(block, pad):
    return np.linalg.norm(block[:2]-pad[:2]) < .0045 and abs(wrap(block[2]-pad[2])) < .095


def choice(bank, block, pad, penalty, scale=.043):
    if home(block, pad):
        return -1, "home", 0.
    r = rotation(block[2])
    error = np.r_[r.T @ (pad[:2]-block[:2]), scale*wrap(pad[2]-block[2])]
    effects = bank[:, 8:] * [1, 1, scale]
    lengths = np.clip((effects @ error)/((effects**2).sum(axis=1)+1e-8), .006, .13)
    mode = int(np.argmin(np.linalg.norm(error-effects*lengths[:, None], axis=1)+penalty))
    midpoint = block[:2] + r @ (bank[mode, :2]+.4*lengths[mode]*bank[mode, 2:4])
    return mode, ("left" if midpoint[0] < 0 else "right"), float(lengths[mode])


def run(layout, path, bank):
    result = read(path/"client/result.json")
    actions = (json.loads(line) for line in (path/"server/action_events.jsonl").open())
    plans, pushes, server_times = [], [], []
    tracker = CoverageTracker(result["initial"]["objects"]["t"][2])
    cooldown = np.zeros(len(bank), dtype=int)
    prev, strokes, last_seen = "observe", 0, None
    begin = active = start = None
    for step, event in zip(result["steps"], actions, strict=True):
        server_times.append(event["seconds"])
        idx = step["action_index"]
        assert idx == event["request_index"] == event["model_t_before"]+1
        after = step["after"]["objects"]
        geom = tracker.observe(idx, after["t"], after["target_t"])
        assert abs(geom["coverage"]-step["coverage"]["coverage"]) < 1e-8
        assert geom["eligible_streak"] == step["coverage"]["eligible_streak"]
        info = event["components"]["push_skill"]
        phase, mode = info["phase"], info["mode"]
        objects = step["before"]["objects"]
        truth, target = (planar(objects[k]) for k in ("t", "target_t"))
        if (last_seen is None or (idx-1)%4 == 0) and info["score"][0] > .48:
            last_seen = idx
        if info["block"] is not None and info["pad"] is not None:
            b, p = np.array(info["block"]), np.array(info["pad"])
            if prev == "observe":
                penalty = .055*(strokes < cooldown)
                vis = choice(bank, b, p, penalty)
                gt = choice(bank, truth, target, penalty)
                half = choice(bank, b, p, penalty, .0215)
                assert vis[:2] == ((-1, "home") if phase == "home" else (mode, info["arm"]))
                offsets = np.diag([.002, .002, np.deg2rad(5)])
                flip = any(home(b+sign*offset, p) != home(b, p) for offset in offsets for sign in (-1, 1))
                cov = result["coverage_initial"] if idx == 1 else result["steps"][idx-2]["coverage"]["coverage"]
                if isinstance(cov, dict):
                    cov = cov["coverage"]
                plans.append(dict(step=idx, mode=vis[0], arm=vis[1], length=vis[2],
                                  gt_mode=gt[0], gt_arm=gt[1], half_mode=half[0], grid_flip=flip,
                                  block_age=idx-last_seen, block_xy_error_mm=float(1000*np.linalg.norm(b[:2]-truth[:2])),
                                  block_yaw_error_deg=float(np.rad2deg(wrap(b[2]-truth[2]))), coverage=cov))
                if vis[0] >= 0:
                    begin, active = b, vis
            strokes = info["strokes"]
            if prev in ("above", "lower") and phase == "retract":
                cooldown[mode] = strokes+3
            if prev == "retract" and phase == "observe" and np.linalg.norm(begin[:2]-b[:2]) < .004:
                cooldown[mode] = strokes+3
            if prev == "lower" and phase == "push":
                start = (idx, planar(step["after"]["objects"]["t"]))
            if prev == "push" and phase == "retract" and start:
                end = planar(step["after"]["objects"]["t"])
                pred = bank[mode, 8:]*active[2]
                dp = rotation(begin[2]).T @ (end[:2]-start[1][:2])
                pushes.append(dict(layout=layout, mode=mode, arm=info["arm"], start=start[0], end=idx,
                                   visual_center_mm=float(1000*np.linalg.norm(b[:2]-p[:2])),
                                   visual_yaw_deg=float(abs(np.rad2deg(wrap(b[2]-p[2])))),
                                   length=active[2], xy_error_mm=float(1000*np.linalg.norm(dp-pred[:2])),
                                   yaw_error_deg=float(abs(np.rad2deg(wrap(end[2]-start[1][2]-pred[2]))))))
                start = None
        prev = phase
    native = result["native_first_success_action"]
    hold = next((s["action_index"] for s in result["steps"] if s["coverage"]["eligible_streak"] >= 10), None)
    strict = native is not None and result["steps"][native-1]["coverage"]["eligible_streak"] >= 10
    client_times = np.array([step["request_seconds"] for step in result["steps"]])
    result_row = dict(layout=layout, source=str(path), n=len(result["steps"]), hold=hold, native=native,
                      strict=strict, last_phase=prev, plans=plans, pushes=pushes,
                      client_ms=float(1000*np.median(client_times)), late_requests=int(sum(client_times > .040)),
                      server_ms=float(1000*np.median(server_times)), overhead_ms=float(1000*np.median(client_times-server_times)),
                      request_total_s=float(sum(client_times)), wall_s=result["elapsed_seconds"])
    return result_row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, default=OLD, help="1,000 步诊断汇总 JSON")
    parser.add_argument("--extended", type=Path, default=NEW, help="1,500 步诊断目录")
    parser.add_argument("--bank", type=Path, default=BANK, help="对应控制器的 head.npz")
    args = parser.parse_args()
    summary = args.extended / "summary.json"
    for path in (args.previous, summary, args.bank):
        if not path.is_file():
            parser.error(f"缺少决策审计输入 {path}")
    carried = set(read(summary)["carried_forward"])
    with np.load(args.bank) as data:
        bank = data["push_bank"]
    runs = []
    for row in read(args.previous)["rows"]:
        layout = row["layout"]
        source = Path(row["source"]) if layout in carried else args.extended / f"layout_{layout}"
        runs.append(run(layout, source, bank))
    assert len(runs) == len({r["layout"] for r in runs}) == 20
    assert {r["layout"] for r in runs} == set(range(10)) | set(range(30,40))
    print("sustained",sum(r["hold"] is not None for r in runs),"native",sum(r["native"] is not None for r in runs))
    for cutoff in (600, 1000, 1500):
        ids = [r["layout"] for r in runs if all(v is not None and v <= cutoff for v in (r["hold"], r["native"]))]
        print("both", cutoff, sorted(ids))
    print("native-step hold", sorted(r["layout"] for r in runs if r["strict"]))
    plans = [p for r in runs for p in r["plans"]]
    print("plans", len(plans), "GT decision flips", sum((p["mode"],p["arm"]) != (p["gt_mode"],p["gt_arm"]) for p in plans),
          "half-weight mode flips", sum(p["mode"] != p["half_mode"] for p in plans),
          "grid home flips", sum(p["grid_flip"] for p in plans))
    print("near-grid ambiguous accepted homes", [(r["layout"], round(p["coverage"],4)) for r in runs
          for p in r["plans"] if p["arm"]=="home" and p["grid_flip"]])
    print("changed choices at historical planning steps")
    for r in sorted(runs,key=lambda v:v["layout"]):
        print(r["layout"],[p["step"] for p in r["plans"] if (p["arm"],p["mode"])!=(p["gt_arm"],p["gt_mode"])])
    print("home entries (layout, step, pre-action coverage)", sorted((r["layout"],p["step"],round(p["coverage"],4))
          for r in runs for p in r["plans"] if p["arm"]=="home"))
    for r in sorted(runs, key=lambda row: row["layout"]):
        p = r["plans"][-1]
        print("layout",r["layout"], "block age histogram",dict(Counter(v["block_age"] for v in r["plans"])),
              "last plan",p["step"],p["arm"],p["mode"],"terminal",r["last_phase"])
        if r["layout"]==3:
            print("first diverging choice",next((x for x in r["plans"] if (x["mode"],x["arm"]) != (x["gt_mode"],x["gt_arm"])),None))
        if r["layout"]==6:
            print("first completed push",r["pushes"][:1])
        if r["layout"]==39:
            print("timing", {k:r[k] for k in ("client_ms","server_ms","overhead_ms","late_requests","request_total_s","wall_s")})
        if r["layout"] in (35,36):
            short = [p for p in r["pushes"] if p["end"] == p["start"]+1]
            geometry = np.array([[p["visual_center_mm"],p["visual_yaw_deg"]] for p in short])
            print("single-step pushes",len(short),"center mm and yaw deg range",geometry.min(axis=0),geometry.max(axis=0))
    pushes = defaultdict(list)
    for r in runs:
        for p in r["pushes"]:
            pushes[p["mode"]].append(p)
    for m, group in sorted(pushes.items(),key=lambda item:-len(item[1])):
        short = [p for p in group if p["length"]<=.04]
        long = [p for p in group if p["length"]>=.08]
        if min(len(short),len(long)) >= 3:
            for label, part in (("short",short),("long",long)):
                print("push residual",m,label,len(part),np.median([[p[k] for k in ("length","xy_error_mm","yaw_error_deg")] for p in part],axis=0))
            break


if __name__ == "__main__":
    main()
