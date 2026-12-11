"""Score completed paired trials against the frozen criteria; works on a partial suite."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time
from collections import Counter

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"fixed_layout92_act_v1"))
from table_pose import wrist_frame

DT = .04
SIDES = ("left","right")


def pose_error(snapshot):
    block,pad=(np.array(snapshot["objects"][key]) for key in ("t","target_t"))
    def yaw(p):
        w,x,y,z=p[3:]
        return math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
    d = math.remainder(yaw(pad)-yaw(block),2*math.pi)
    xy = float(np.linalg.norm(pad[:2]-block[:2]))
    return math.hypot(xy,.043*d),xy,d


def tip(pose):
    w=wrist_frame(pose)
    return w[:3,3]+.15757*w[:3,0]


def smoothness(samples):
    total=dict()
    for (phase,side),segments in samples.items():
        acc=[[],[]]
        path=[0.,0.]
        hand_travel=0.
        for segment in segments:
            for i in range(2):
                values=np.asarray([x[i] for x in segment])
                path[i] += float(np.linalg.norm(np.diff(values,axis=0),axis=1).sum())
                if len(values)>=3:
                    acc[i].append(np.diff(values,n=2,axis=0)/DT**2)
            tips=np.array([x[2] for x in segment])
            hand_travel+=float(np.linalg.norm(np.diff(tips,axis=0),axis=1).sum())
        rms=[float(np.sqrt(np.mean(np.concatenate(values)**2))) if values else None for values in acc]
        total[phase+"_"+side]=dict(steps=sum(map(len,segments)),eligible_triples=sum(max(0,len(s)-2) for s in segments),
                                   command_rms_rad_s2=rms[0],measured_rms_rad_s2=rms[1],sent_path_rad=path[0],
                                   measured_path_rad=path[1],tip_path_m=hand_travel)
    return total


def score(path):
    result=json.loads((path/"client/result.json").read_text())
    previous_phase, strokes, attempt = "observe",0,None
    samples,events,last_keys={},[],set()
    forward_states=[s["sent_state"] for s in result["steps"]]
    with (path/"server/action_events.jsonl").open() as f:
        for i,(s,line) in enumerate(zip(result["steps"],f,strict=True)):
            e=json.loads(line)
            idx=s["action_index"]
            assert e["request_index"]==idx
            info=e["components"]["push_skill"]
            phase=previous_phase
            if info["strokes"]>strokes:
                assert attempt is None and info["strokes"]==strokes+1
                strokes=info["strokes"]
                before=pose_error(s["before"])
                attempt=dict(start=idx,arm=info["arm"],mode=info["mode"],confirmed=False,effective=False,
                             before_error_m=before[0],before_xy_m=before[1],before_yaw_rad=before[2],
                             before_coverage=(result["coverage_initial"] if i==0 else result["steps"][i-1]["coverage"]["coverage"]))
                events.append(attempt)
                phase="above"
            elif previous_phase=="observe" and info["phase"]=="home":
                phase="home"
            if previous_phase=="retract" and info["phase"]=="observe":
                after=pose_error(s["after"])
                gain=attempt["before_error_m"]-after[0]
                attempt.update(end=idx,confirmed=True,effective=(gain>=.003),gain_m=gain,
                               after_xy_m=after[1],after_yaw_rad=after[2],after_coverage=s["coverage"]["coverage"])
                attempt=None
            sides=SIDES if phase in ("observe","home") else [info["arm"]]
            current_keys=set()
            for side in sides:
                key=phase,side
                current_keys.add(key)
                segments=samples.setdefault(key,[])
                if key not in last_keys:
                    segments.append([])
                cmd=s["arm_targets"][side+"_arm_joint_state"]["target"]
                actual=s["after"]["robots"][side+"_arm"]["arm"]
                segments[-1].append((cmd,actual,tip(forward_states[i][side+"_ee_pose"])))
            last_keys=current_keys
            previous_phase=info["phase"]
    hold=next((s["action_index"] for s in result["steps"] if s["coverage"]["eligible_streak"]>=10),None)
    native=result["native_first_success_action"]
    eff=[a for a in events if a["effective"]]
    return dict(native=native,hold=hold,terminal_coverage=result["coverage_final"],termination=result["termination_reason"],
                cutoffs={k:dict(hold=hold is not None and hold<=k,native=native is not None and native<=k)
                         for k in (600,1000,1500)},attempts=len(events),effective=len(eff),
                first_effective=eff[0]["end"] if eff else None,strokes=events,smoothness=smoothness(samples),
                initial=result["initial"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--wait", action="store_true", help="score once all assigned runs have a terminal record")
    args=parser.parse_args()
    records = args.suite / "outcomes.json"
    terminal = {"complete", "exception", "infrastructure_or_reset_unverified"}
    while True:
        rows = json.loads(records.read_text())
        if not args.wait or all(row.get("status") in terminal for row in rows):
            break
        time.sleep(12)
    scored={r["run"]:score(args.suite/r["run"]) for r in rows if r.get("status")=="complete"}
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"per_run.json").write_text(json.dumps(scored,indent=2)+"\n")
    def category(on, off):
        if any(row.get("status") not in terminal for row in (on, off)):
            return "pending"
        if any(row.get("status") != "complete" for row in (on, off)):
            return "ended_missing"
        return {(True, True): "both", (False, False): "neither",
                (True, False): "on_only", (False, True): "off_only"}[on["sustained"], off["sustained"]]

    counts = Counter()
    same_pair_gpu = {}
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        assert a["pair"] == b["pair"] and a["on"] != b["on"]
        if a.get("gpu") and b.get("gpu"):
            assert a["gpu"] == b["gpu"]
            same_pair_gpu[a["pair"]] = a["gpu"]
        on, off = (a,b) if a["on"] else (b,a)
        counts[category(on, off)] += 1
    summary = dict(planned_runs=len(rows), planned_pairs=len(rows)//2,
                   statuses=dict(Counter(r.get("status","pending") for r in rows)),
                   pair_categories=dict(counts), pair_gpu_uuid=same_pair_gpu,
                   on_sustained=sum(r.get("sustained") is True for r in rows if r["on"]),
                   off_sustained=sum(r.get("sustained") is True for r in rows if not r["on"]))
    (args.output/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2), flush=True)
    with (args.output/"pairs.csv").open("w") as fp:
        columns = ("pair", "layout", "rep", "category", "on_native_step", "off_native_step",
                   "on_hold_step", "off_hold_step", "on_final_coverage", "off_final_coverage",
                   "on_effective", "on_attempts", "off_effective", "off_attempts",
                   "on_first_effective", "off_first_effective", "initial_object_max_abs_diff",
                   "initial_joint_max_abs_diff", "on_run", "off_run", "on_status", "off_status",
                   "on_sustained", "off_sustained", "on_native", "off_native")
        table = csv.DictWriter(fp, fieldnames=columns)
        table.writeheader()
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            on, off = (a, b) if a["on"] else (b, a)
            pair = dict(pair=a["pair"], layout=a["layout"], rep=a["rep"], category=category(on, off))
            for side, row in (("on", on), ("off", off)):
                data = scored.get(row["run"], {})
                values = dict(run=row["run"], status=row.get("status", "pending"),
                              native=row.get("native"), sustained=row.get("sustained"),
                              native_step=data.get("native"), hold_step=data.get("hold"),
                              final_coverage=data.get("terminal_coverage", row.get("terminal_coverage")),
                              effective=data.get("effective"), attempts=data.get("attempts"),
                              first_effective=data.get("first_effective"))
                pair.update({f"{side}_{key}": value for key, value in values.items()})
            if on["run"] in scored and off["run"] in scored:
                left, right = (scored[row["run"]]["initial"] for row in (on, off))
                pair["initial_object_max_abs_diff"] = max(
                    np.max(np.abs(np.subtract(left["objects"][key], right["objects"][key])))
                    for key in ("t", "target_t"))
                pair["initial_joint_max_abs_diff"] = max(
                    np.max(np.abs(np.subtract(left["robots"][key+"_arm"]["arm"], right["robots"][key+"_arm"]["arm"])))
                    for key in SIDES)
            table.writerow(pair)


if __name__=="__main__":
    main()
