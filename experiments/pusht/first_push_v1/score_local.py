"""Score the two fixed first-stroke attempts, retaining missing local endpoints."""
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "retract_yaw_v1"))
from score import measure, pose_error, tip, wrap


def yaw(p):
    w,x,y,z = p[3:]
    return math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))


def score(suite):
    bank = np.load("outputs/pusht/train/multilayout_diverse_v1/head.npz")["push_bank"]
    summary, traces = {}, {}
    for name,scale in (("off",0.),("push_only",.15)):
        p = suite/name
        s = summary[name] = dict(verified=(p/"verified.json").is_file(), complete=False)
        if not s["verified"]:
            continue
        result = json.loads((p/"client/result.json").read_text())
        rows = result["steps"]
        info = [json.loads(l)["components"]["push_skill"] for l in (p/"server/action_events.jsonl").read_text().splitlines()]
        s.update(actions=len(rows), termination=result["termination_reason"])
        for prev,cur in zip(["observe"]+[x["phase"] for x in info],info):
            assert cur["prior_applied_scale"] == (scale if prev=="push" else 0.)
        seg = next((x for x in measure(p,bank)["segments"] if x["stroke"]==1), None)
        if seg is None:
            continue
        start = seg["first_push"]-1
        pre = rows[start]
        tips = {k:tip(pre["sent_state"][k+"_ee_pose"]).tolist() for k in ("left","right")}
        s.update(first_push=start+1,arm=seg["arm"],template=seg["template"],
                 matched=seg["arm"]=="right" and seg["template"]==1,
                 pre_snapshot=pre["before"],pre_tips=tips)
        if seg.get("after_retract") is None:
            continue
        end = seg["retract_end"]
        final = rows[end-1]["after"]
        e,xy,angle = pose_error(final)
        series = np.array([tip(r["sent_state"][seg["arm"]+"_ee_pose"])[:2]
                           for r in rows[start:seg["last_push"]+1]])
        s.update(complete=True,end=end,last_push=seg["last_push"],E_mm=1000*e,xy_mm=1000*xy,
                 signed_yaw_deg=np.degrees(angle),coverage=rows[end-1]["coverage"]["coverage"],
                 block_turn_deg=np.degrees(wrap(yaw(final["objects"]["t"])-yaw(pre["before"]["objects"]["t"]))),
                 tip_path_xy_mm=1000*np.linalg.norm(np.diff(series,axis=0),axis=1).sum(),
                 tip_along_push_mm=seg["tip_net_mm"])
        traces[name]=np.array([np.concatenate([r["action"][side+"_arm_joint_state"] for side in ("left","right")])
                               for r in rows[:end]])
    a,b=summary["off"],summary["push_only"]
    if all("first_push" in s for s in (a,b)):
        pa,pb=a["pre_snapshot"],b["pre_snapshot"]
        gaps=dict(arm_joints_rad={},tip_xyz_mm={},object_xyz_mm={})
        for side in ("left","right"):
            key=side+"_arm"
            gaps["arm_joints_rad"][side]=(np.array(pb["robots"][key]["arm"])-pa["robots"][key]["arm"]).tolist()
            gaps["tip_xyz_mm"][side]=(1000*(np.array(b["pre_tips"][side])-a["pre_tips"][side])).tolist()
        for key in ("t","target_t"):
            gaps["object_xyz_mm"][key]=(1000*(np.array(pb["objects"][key][:3])-pa["objects"][key][:3])).tolist()
        gaps["block_yaw_deg"]=np.degrees(wrap(yaw(pb["objects"]["t"])-yaw(pa["objects"]["t"])))
        gaps["flag"]=bool(a["first_push"]!=b["first_push"] or np.max(np.abs(list(gaps["arm_joints_rad"].values())))>1e-6
                          or max(np.linalg.norm(v) for v in gaps["tip_xyz_mm"].values())>.1
                          or np.linalg.norm(gaps["object_xyz_mm"]["t"])>.1 or abs(gaps["block_yaw_deg"])>.1)
        summary["pre_push_differences"]=gaps
    if len(traces)==2:
        n=min(map(len,traces.values()))
        diff=traces["push_only"][:n]-traces["off"][:n]
        i,j=np.unravel_index(np.argmax(np.abs(diff)),diff.shape)
        start=max(a["first_push"],b["first_push"])
        summary["paired"]=dict(delta_E_mm=b["E_mm"]-a["E_mm"],joint_command_steps=n,
                               max_abs_rad=abs(diff[i,j]),signed_peak_rad=diff[i,j],step=int(i+1),
                               joint=f"{('left','right')[j//6]}_J{j%6+1}",rms_rad=np.sqrt(np.mean(diff**2)),
                               first_common_push_max_rad=float(np.max(abs(diff[start-1])))
                               if start<=min(a["last_push"],b["last_push"]) else None)
    return summary


if __name__ == "__main__":
    suite=Path(sys.argv[1])
    with (suite/"summary.json").open("x") as out:
        json.dump(score(suite),out,indent=2,allow_nan=False)
        out.write("\n")
