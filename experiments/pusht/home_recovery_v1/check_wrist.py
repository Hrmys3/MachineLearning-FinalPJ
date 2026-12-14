"""Evaluate the selected right-wrist candidate on the remaining development paths."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from compare_views import ROOT, TablePose, compare, cv2, read


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screen",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    screen=read(args.screen/"summary.json")
    with (args.screen/"observations.csv").open() as fh:
        truth={(r["group"],r["directory"],int(r["layout"]),int(r["step"])):r for r in csv.DictReader(fh)}
    cv2.setNumThreads(1)
    with np.load(ROOT/"outputs/pusht/train/multilayout_diverse_v1/head.npz") as h:
        model=TablePose(dict(h))
    rows=[]
    inputs=[]
    for r in screen["runs"]:
        if r["group"]=="release" and r["layout"] in (6,30,39):
            continue
        by_view=compare(model,r) if r["home_step"] is not None else []
        obs=[x for x in by_view if x["view"]=="cam_right_wrist"]
        inputs.extend([dict(path=r["path"],**x) for x in obs])
        first=next((x["step"] for x in obs if x["exit_signal"]),None)
        when=truth[r["group"],Path(r["path"]).name,r["layout"],first] if first else {}
        rows.append(dict(group=r["group"],layout=r["layout"],path=r["path"],entered_home=r["home_step"] is not None,
                         checked=len(obs),accepted=sum(x["accepted"] for x in obs),first=first,
                         at_trigger_coverage=float(when["true_coverage"]) if first else None,
                         eligible=when.get("true_eligible")=="True",would_reenter=when.get("would_reenter_home")=="True",
                         hold=r["hold"],native=r["native"]))
    assert len(rows)==23
    blocked=[r["path"] for r in rows if r["first"] and (r["eligible"] or r["hold"] and r["native"] or r["would_reenter"])]
    result=dict(plan_sha256=hashlib.sha256(Path(__file__).with_name("WRIST_CHECK.md").read_bytes()).hexdigest(),
                rows=rows,blocked_by=blocked)
    encoded=json.dumps(result,indent=2,allow_nan=False)
    args.output.mkdir(parents=True,exist_ok=False)
    with (args.output/"observations.csv").open("w") as fh:
        writer=csv.DictWriter(fh,fieldnames=list(inputs[0]))
        writer.writeheader()
        writer.writerows(inputs)
    (args.output/"summary.json").write_text(encoded+"\n")
    print("Triggered:",[(r["group"],r["layout"],r["first"],r["at_trigger_coverage"]) for r in rows if r["first"]])
    print("Blocks closed-loop admission:", blocked)


if __name__=="__main__":
    main()
