"""Screen two prespecified visual exit rules on logged home-phase observations."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from mlpj.pusht.coverage import target_coverage


ROOT = Path(__file__).resolve().parents[3]
CHECKS = ROOT / "outputs/pusht/checks"


def read(p):
    return json.loads(p.read_text())


def planar_pose(q):
    x, y, _, w, i, j, k = q
    return np.array([x, y, math.atan2(2*(w*k+i*j), 1-2*(j*j+k*k))])


def as_pose(planar):
    x, y, yaw = planar
    return [x,y,0,math.cos(yaw/2),0,0,math.sin(yaw/2)]


def discrepancy(a,b):
    return (1000*float(np.linalg.norm(a[:2]-b[:2])),
            math.degrees(math.remainder(a[2]-b[2],2*math.pi)))


def screen(group, layout, path):
    result = read(path/"client/result.json")
    verified = read(path/"verified.json")
    assert result["layout_id"] == layout == verified["layout"]
    first = dict(A=None,B=None)
    counts = dict(A=0,B=0)
    home = None
    samples = []
    with (path/"server/action_events.jsonl").open() as log:
        for i,(step,line) in enumerate(zip(result["steps"],log,strict=True)):
            e=json.loads(line)
            idx=step["action_index"]
            assert idx==i+1==e["request_index"]==e["model_t_before"]+1
            p=e["components"]["push_skill"]
            if p["phase"]!="home":
                assert home is None, "unexpected exit from original home phase"
                continue
            entry=home is None
            if entry:
                home=idx
            if not entry and i%4:
                continue
            vb,vp=np.asarray(p["block"]),np.asarray(p["pad"])
            block,pad=(step["before"]["objects"][k] for k in ("t","target_t"))
            gb,gp=planar_pose(block),planar_pose(pad)
            dist,yaw=discrepancy(vb,vp)
            cov=target_coverage(as_pose(vb),as_pose(vp))
            actual_cov=target_coverage(block,pad)
            logged=result["steps"][i-1]["coverage"]["coverage"] if i else result["coverage_initial"]
            assert abs(actual_cov-logged)<1e-7
            valid=p["score"][0]>.48
            eligible=actual_cov>=.8 and block[2]-result["initial"]["objects"]["t"][2]<=.010
            row=dict(group=group,layout=layout,directory=path.name,step=idx,entry=entry,
                     score=p["score"][0],valid=bool(valid),visual_mm=dist,visual_deg=yaw,visual_coverage=cov,
                     true_mm=discrepancy(gb,gp)[0],true_deg=discrepancy(gb,gp)[1],true_coverage=actual_cov,
                     block_bias_mm=discrepancy(vb,gb)[0],pad_bias_mm=discrepancy(vp,gp)[0],
                     block_yaw_bias_deg=discrepancy(vb,gb)[1],pad_yaw_bias_deg=discrepancy(vp,gp)[1],
                     coverage_with_true_pad=target_coverage(as_pose(vb),pad),
                     coverage_with_true_block=target_coverage(block,as_pose(vp)),
                     true_eligible=bool(eligible),would_reenter_home=bool(dist<4.5 and abs(math.radians(yaw))<.095))
            samples.append(row)
            if entry:
                continue
            for key,condition in (("A",dist>=8 or abs(yaw)>=10),("B",cov<.78)):
                counts[key]=counts[key]+1 if valid and condition else 0
                if counts[key]==3 and first[key] is None:
                    first[key]=row
    return dict(group=group,layout=layout,path=str(path.relative_to(ROOT)),home_step=home,
                fresh_checks=max(0,len(samples)-1),valid_fresh=sum(x["valid"] for x in samples[1:]),
                end_coverage=verified["final_coverage"],hold=verified["sustained"],native=verified["native"],
                first=first),samples


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    old=read(CHECKS/"diverse_1000_20_v1/summary.json")["rows"]
    extended=CHECKS/"diverse_1500_v1"
    carried=set(read(extended/"summary.json")["carried_forward"])
    cases=[("release",r["layout"],ROOT/r["source"] if r["layout"] in carried else extended/f"layout_{r['layout']}") for r in old]
    assert {r[1] for r in cases}==set(range(10))|set(range(30,40)) and len(cases)==20
    yaw=ROOT/"outputs/pusht/eval/retract_yaw_v1"
    for job in read(yaw/"progress.json"):
        assert job["status"]=="verified"
        cases.append(("retract_yaw",job["layout"],(yaw/job["verified"]).parent))
    runs,events=[],[]
    for group,layout,path in cases:
        summary,samples=screen(group,layout,path)
        runs.append(summary)
        events.extend(samples)
    release={r["layout"]:r for r in runs if r["group"]=="release"}
    decision={}
    for key in ("A","B"):
        hits=[r for r in release.values() if r["first"][key] is not None]
        protected=[r["layout"] for r in hits if r["layout"] in (6,30)]
        aligned=[r["layout"] for r in hits if r["first"][key]["true_eligible"]]
        again=[r["layout"] for r in hits if r["first"][key]["would_reenter_home"]]
        decision[key]=dict(triggered=sorted(r["layout"] for r in hits), protected=protected,eligible_at_trigger=aligned,
                           immediate_reentry=again,admit=release[39]["first"][key] is not None and not (protected or aligned or 39 in again))
    args.output.mkdir(parents=True,exist_ok=False)
    with (args.output/"observations.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=list(events[0]))
        writer.writeheader()
        writer.writerows(events)
    (args.output/"summary.json").write_text(json.dumps(dict(plan_sha256=hashlib.sha256(Path(__file__).with_name("PLAN.md").read_bytes()).hexdigest(),runs=runs,decision=decision),indent=2)+"\n")
    print(json.dumps(decision))


if __name__=="__main__":
    main()
