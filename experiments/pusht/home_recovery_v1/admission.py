"""Check the combined rule and verify its implementation on the original inputs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from compare_views import ROOT, cv2, read
from fixed92_paths import ROBODOJO
from home_recovery import RecoverableHomePolicy


def records(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def verify_original_inputs(run, head, expected):
    path=ROOT/run["path"]
    client=read(path/"client/result.json")
    robot=ROBODOJO/"Assets/Robots/x5/X5A.urdf"
    policy=RecoverableHomePolicy(head,robot)
    previous=None
    with (path/"server/action_events.jsonl").open() as f:
        for i,(line,step) in enumerate(zip(f,client["steps"],strict=True)):
            event=json.loads(line)
            info=event["components"]["push_skill"]
            prior=previous
            previous=info["block"]
            idx=i+1
            if idx<=run["home_step"] or i%4:
                continue
            policy.phase="home"
            policy.block=np.array(prior)
            policy.pad=np.array(info["pad"])
            with np.load(path/"server"/f"received_observation_{idx:04d}.npz") as archive:
                images=dict(archive)
            for key,image in images.items():
                assert hashlib.sha256(image.tobytes()).hexdigest()==step["sent_cameras"][key]["sha256"]
            policy.observe(i,images,step["sent_state"])
            np.testing.assert_allclose(policy.block,previous,atol=1e-8,rtol=0)
            if policy.recovery["triggered"]:
                assert idx==expected and policy.phase=="observe"
                return
    assert expected is None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    checks=ROOT/"outputs/pusht/checks"
    screen=checks/"home_recovery_screen_v1"
    runs=read(screen/"summary.json")["runs"]
    obs={(x["group"],x["directory"],int(x["layout"]),int(x["step"])):x for x in records(screen/"observations.csv")}
    primary=[r for r in runs if r["group"]=="release" and r["layout"] in (39,6,30)]
    main_paths={r["layout"]:r["path"] for r in primary}
    wrist=records(checks/"home_recovery_wrist_checked_v1/observations.csv")
    for row in records(checks/"home_recovery_views_v1/views.csv"):
        if row["view"]=="cam_right_wrist":
            wrist.append(dict(row,path=main_paths[int(row["layout"])]))
    runs_by_path={r["path"]:r for r in runs}
    first={}
    for row in wrist:
        p=row["path"]
        idx=int(row["step"])
        r=runs_by_path[p]
        s=obs[r["group"],Path(p).name,r["layout"],idx]
        if row["exit_signal"]=="True" and s["valid"]=="True" and s["would_reenter_home"]=="False":
            first.setdefault(p,dict(step=idx,eligible=s["true_eligible"]=="True",double_success=r["hold"] and r["native"]))
    cv2.setNumThreads(1)
    with np.load(ROOT/"outputs/pusht/train/multilayout_diverse_v1/head.npz") as archive:
        model=dict(archive)
    for r in primary:
        verify_original_inputs(r,model,first.get(r["path"],{}).get("step"))
    ok=(main_paths[39] in first and all(main_paths[k] not in first for k in (6,30))
        and not any(v["eligible"] or v["double_success"] for v in first.values()))
    args.output.mkdir(parents=True,exist_ok=False)
    out=dict(cases=len(runs),first=first,admit=ok,plan_sha256=hashlib.sha256(Path(__file__).with_name("PROBE.md").read_bytes()).hexdigest())
    (args.output/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out)


if __name__=="__main__":
    main()
