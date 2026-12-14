"""Re-run the released pose estimator on hash-verified single-camera home observations."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from screen import ROOT, as_pose, discrepancy, planar_pose, read, target_coverage

sys.path.insert(0, str(ROOT/"experiments/pusht/fixed_layout92_act_v1"))
from table_pose import CAMS, TablePose


def compare(detector, run):
    path = ROOT/run["path"]
    client = read(path/"client/result.json")
    rows = []
    previous = None
    streaks = dict.fromkeys(("all", *CAMS), 0)
    with (path/"server/action_events.jsonl").open() as events:
        for i,(action,line) in enumerate(zip(client["steps"],events,strict=True)):
            event = json.loads(line)
            idx = event["request_index"]
            assert idx == action["action_index"] == i+1
            info = event["components"]["push_skill"]
            prior = previous
            previous = None if info["block"] is None else np.array(info["block"])
            if idx<=run["home_step"] or i%4:
                continue
            assert info["phase"]=="home" and prior is not None
            with np.load(path/"server"/f"received_observation_{idx:04d}.npz") as archive:
                images = dict(archive)
            assert set(images)==set(CAMS)
            for key,image in images.items():
                assert hashlib.sha256(image.tobytes()).hexdigest()==action["sent_cameras"][key]["sha256"]
            wrists=[action["sent_state"][s+"_ee_pose"] for s in ("left","right")]
            truth=planar_pose(action["before"]["objects"]["t"])
            for name in streaks:
                subset=images if name=="all" else {name:images[name]}
                estimate,score=detector.detect(subset,wrists,"block",prior)
                accepted=bool(score>.48)
                if name=="all":
                    np.testing.assert_allclose(score,info["score"][0],rtol=0,atol=2e-5)
                    np.testing.assert_allclose(estimate if accepted else prior,previous,rtol=0,atol=1e-8)
                err=yaw=cov=None
                if accepted:
                    err,yaw=discrepancy(estimate,truth)
                    cov=target_coverage(as_pose(estimate),as_pose(info["pad"]))
                streaks[name]=streaks[name]+1 if accepted and cov<.78 else 0
                rows.append(dict(layout=run["layout"],step=idx,view=name,score=score,accepted=accepted,
                                 xy_error_mm=err,abs_yaw_error_deg=abs(yaw) if accepted else None,
                                 coverage=cov,exit_signal=streaks[name]>=3))
    assert len(rows)==4*run["fresh_checks"]
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screen",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    runs=read(args.screen)["runs"]
    cv2.setNumThreads(1)
    head=ROOT/"outputs/pusht/train/multilayout_diverse_v1/head.npz"
    with np.load(head) as archive:
        detector=TablePose(dict(archive))
    rows=[]
    stats=[]
    for run in runs:
        if run["group"]!="release" or run["layout"] not in (39,6,30):
            continue
        assert read(ROOT/run["path"]/"verified.json")["head_sha256"]==hashlib.sha256(head.read_bytes()).hexdigest()
        subset=compare(detector,run)
        rows.extend(subset)
        for name in ("all", *CAMS):
            obs=[x for x in subset if x["view"]==name]
            valid=[x for x in obs if x["accepted"]]
            def median(key):
                return float(np.median([x[key] for x in valid])) if valid else None
            stats.append(dict(layout=run["layout"],view=name,checks=len(obs),accepted=len(valid),
                              median_center_error_mm=median("xy_error_mm"),median_yaw_error_deg=median("abs_yaw_error_deg"),
                              median_estimated_coverage=median("coverage"),
                              first_exit=next((x["step"] for x in obs if x["exit_signal"]),None)))
    assert len(stats)==12
    args.output.mkdir(parents=True,exist_ok=False)
    with (args.output/"views.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result=dict(plan_sha256=hashlib.sha256(Path(__file__).with_name("VIEW_DIAGNOSTIC.md").read_bytes()).hexdigest(),views=stats)
    (args.output/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(stats))


if __name__=="__main__":
    main()
