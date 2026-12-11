"""Measure physical progress through each push and the following retraction."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "act_prior_ablation_v1"))
from score_pairs import pose_error, tip
from table_pose import rot2, wrap


def load(path):
    return json.loads(path.read_text())


def point(snapshot, coverage):
    _, center, yaw = pose_error(snapshot)
    return dict(objects=snapshot["objects"], center_mm=1000*center, yaw_deg=float(np.degrees(yaw)), coverage=coverage)


def measure(directory, bank):
    result = load(directory/"client/result.json")
    rows = result["steps"]
    previous = "observe"
    strokes = 0
    segments = []
    current = None
    with (directory/"server/action_events.jsonl").open() as events:
        for i, (step, line) in enumerate(zip(rows, events, strict=True)):
            idx = i+1
            event = json.loads(line)
            assert step["action_index"] == event["request_index"] == idx
            info = event["components"]["push_skill"]
            phase = info["phase"]
            if info["strokes"] > strokes:
                assert current is None and info["strokes"] == strokes+1
                strokes += 1
                block = np.asarray(info["block"])
                template = bank[info["mode"]]
                rotation = rot2(block[2])
                direction = rotation @ template[2:4]
                contact = block[:2] + rotation @ template[:2]
                start = contact - .020*direction
                unit = direction / np.linalg.norm(direction)
            if previous == "push":
                side = info["arm"]
                if current is None:
                    coverage = rows[i-1]["coverage"]["coverage"] if i else result["coverage_initial"]
                    tip0 = tip(step["sent_state"][side+"_ee_pose"])[:2]
                    current = dict(stroke=strokes, arm=side, template=info["mode"], first_push=idx, push_steps=0,
                                   contact_xy=contact.tolist(), start_xy=start.tolist(), direction=unit.tolist(),
                                   near_high_step=None, before=point(step["before"],coverage), exit=None, after_retract=None,
                                   tip_net_mm=None, retained_yaw_gain_deg=None)
                    segments.append(current)
                current["push_steps"]+=1
                b,p = np.asarray(info["block"]), np.asarray(info["pad"])
                if current["near_high_step"] is None and np.linalg.norm(b[:2]-p[:2]) < .004 and abs(wrap(b[2]-p[2])) >= .095:
                    current["near_high_step"]=idx
                if phase=="retract":
                    current.update(last_push=idx, exit=point(step["after"],step["coverage"]["coverage"]))
                    # The next request carries the wrist observation following this executed action.
                    if i+1<len(rows):
                        tip1 = tip(rows[i+1]["sent_state"][side+"_ee_pose"])[:2]
                        current["tip_net_mm"]=float(1000*((tip1-tip0) @ unit))
                        current["tip_past_planned_contact_mm"]=float(1000*((tip1-contact) @ unit))
            if previous=="retract" and phase=="observe" and current is not None:
                end = point(step["after"],step["coverage"]["coverage"])
                before=current["before"]
                current.update(retract_end=idx, after_retract=end,
                               retained_yaw_gain_deg=abs(before["yaw_deg"])-abs(end["yaw_deg"]),
                               center_gain_mm=before["center_mm"]-end["center_mm"],
                               retained_coverage_gain=end["coverage"]-before["coverage"])
                current=None
            previous=phase
    return dict(initial=result["initial"], segments=segments, planned_strokes=strokes)


def summary(segments):
    def median(key):
        values=[p[key] for p in segments if p.get(key) is not None]
        return float(np.median(values)) if values else None
    gains=[p["retained_yaw_gain_deg"] for p in segments if p["retained_yaw_gain_deg"] is not None]
    return dict(pushes=len(segments),single_step=sum(p["push_steps"]==1 and p["exit"] is not None for p in segments),
                completed_retractions=len(gains),retained_yaw_improved=sum(v>0 for v in gains),
                median_push_steps=median("push_steps"), median_tip_net_mm=median("tip_net_mm"),
                median_retained_yaw_gain_deg=median("retained_yaw_gain_deg"), median_center_gain_mm=median("center_gain_mm"),
                median_retained_coverage_gain=median("retained_coverage_gain"))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite",type=Path)
    parser.add_argument("--wait",action="store_true")
    args=parser.parse_args()
    suite=args.suite
    while True:
        jobs=load(suite/"progress.json")
        if not args.wait or all(j["status"] in ("verified","exception") for j in jobs):
            break
        time.sleep(12)
    bank=np.load("outputs/pusht/train/multilayout_diverse_v1/head.npz")["push_bank"]
    detail, report, starts = {},[],{}
    for job in jobs:
        if job["status"]!="verified":
            report.append(dict(layout=job["layout"],gate=job["gate"],status=job["status"]))
            continue
        path=suite/job["attempts"][-1]["dir"]
        verified=load(path/"verified.json")
        traces=measure(path,bank)
        starts[(job["layout"],job["gate"])]=traces["initial"]
        seg=traces["segments"]
        detail[path.name]=seg
        report.append(dict(layout=job["layout"],gate=job["gate"],status=job["status"],steps=verified["steps"],
                           sustained=verified["sustained"],native=verified["native"],hold_step=verified["first_sustained"],
                           final_coverage=verified["final_coverage"],all_pushes=summary(seg),
                           near_center_high_yaw=summary([s for s in seg if s["near_high_step"] is not None])))
    initial_gaps={}
    for layout in sorted({j["layout"] for j in jobs}):
        if all((layout,g) in starts for g in (False,True)):
            a,b=(starts[layout,g] for g in (False,True))
            initial_gaps[layout]=dict(objects=max(float(np.max(np.abs(np.subtract(a["objects"][k],b["objects"][k])))) for k in ("t","target_t")),
                                      joints=max(float(np.max(np.abs(np.subtract(a["robots"][k]["arm"],b["robots"][k]["arm"])))) for k in ("left_arm","right_arm")))
    output=suite/"scored"
    output.mkdir(exist_ok=False)
    (output/"pushes.json").write_text(json.dumps(detail,indent=2,allow_nan=False)+"\n")
    (output/"summary.json").write_text(json.dumps(dict(runs=report,initial_max_abs_diff=initial_gaps),indent=2,allow_nan=False)+"\n")
    print(output,flush=True)


if __name__=="__main__":
    main()
