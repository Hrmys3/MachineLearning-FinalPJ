"""Recompute the fixed-observation ACT prior intervention against released servo targets."""
import argparse
from collections import deque
import csv
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments/pusht"
sys.path.insert(0, str(EXP / "fixed_layout92_act_v1"))
from push_skill_policy import PushPolicy
from table_pose import wrist_frame

CHECKS = ROOT / "outputs/pusht/checks"
OLD = CHECKS / "diverse_1000_20_v1/summary.json"
EXTENDED = CHECKS / "diverse_1500_v1"
HEAD = ROOT / "outputs/pusht/train/multilayout_diverse_v1/head.npz"
URDF = ROOT / "third_party/pusht/RoboDojo/Assets/Robots/x5/X5A.urdf"
LAYOUTS = (0, 3, 5, 6, 9)
SIDES = ("left", "right")
ARM = np.r_[0:6, 7:13]
KEYS = ("left_arm_joint_state", "left_ee_joint_state", "right_arm_joint_state", "right_ee_joint_state")
STAGE = dict(above="approach", lower="approach", push="push", retract="retract", observe="rest", home="rest")


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def packed(action):
    return np.concatenate([action[k] for k in KEYS])


def fused(history, chunk, weights):
    history.appendleft(chunk)
    aligned = [past[age] for age, past in enumerate(history)]
    return np.average(aligned, axis=0, weights=weights[:len(history)]).astype(np.float32)


def replay(layout, run_dir, model):
    protocol = load(run_dir/"server/protocol.json")
    assert protocol["local_head"]["head_sha256"] == sha(HEAD)
    assert not protocol.get("compact_transit", False)
    assert protocol["fusion"]["absolute_weight"] == .75 and protocol["execution_horizon"] == 1
    weights = protocol["target_overlap_weights_newest_first"]
    assert weights == [.6, .3, .1]
    assert not any(k in protocol for k in ("arm_target_limits", "left_tip_xy"))
    client = load(run_dir/"client/result.json")
    assert client["layout_id"] == layout
    on, off = (PushPolicy(model, URDF, act_prior_scale=scale) for scale in (.15, 0.))
    on_history, off_history = deque(maxlen=3), deque(maxlen=3)
    out = []
    max_err = dict(chunk=0., server=0., client=0., native_arm=0., gripper_difference=0.)
    image_sets = 0
    with (run_dir/"server/action_events.jsonl").open() as events, (run_dir/"server/observation_events.jsonl").open() as obs:
        for line, obs_line, step in zip(events, obs, client["steps"], strict=True):
            event, observation = json.loads(line), json.loads(obs_line)
            idx = step["action_index"]
            assert idx == event["request_index"] == observation["sequence"] == event["model_t_before"]+1
            assert event["observation_sequence"] == idx and event["actual_forwards_this_request"] == 1
            assert observation["state"] == step["sent_state"]
            state = observation["state"]
            saved = event["components"]
            recorded = saved["push_skill"]
            t = idx-1
            images = {}
            if t % 4 == 0 or on.block is None:
                name = "received_observation.npz" if idx == 1 else f"received_observation_{idx:04d}.npz"
                with np.load(run_dir/"server"/name) as archive:
                    images = dict(archive)
                for key, image in images.items():
                    digest = hashlib.sha256(image.tobytes()).hexdigest()
                    assert digest == step["sent_cameras"][key]["sha256"] == observation["cameras"][key]["sha256"]
                image_sets += 1
            # Only one RGB estimate per historical observation; both policies get exactly that estimate.
            on.observe(t, images, state)
            off.block, off.pad, off.state, off.t = on.block, on.pad, state, t
            for value, key in ((on.block,"block"), (on.pad,"pad")):
                if recorded[key] is None:
                    assert value is None
                else:
                    np.testing.assert_allclose(value,recorded[key],rtol=0,atol=1e-8)
            base = np.asarray(saved["base_chunk_prefix"], dtype=np.float32)
            assert base.shape == (3,14)
            previous = on.phase
            on_chunk, info = on.targets(base)
            off_chunk, other = off.targets(base)
            for key in ("phase","arm","mode","strokes"):
                assert info[key] == recorded[key] == other[key]
            # A completed transition is logged after calculating the Cartesian target.
            phase = previous
            if phase == "observe" and info["strokes"] > 0 and info["phase"] == "above":
                phase = "above"
            if previous == "observe" and info["phase"] == "home":
                phase = "home"
            sent, zero = fused(on_history,on_chunk,weights), fused(off_history,off_chunk,weights)
            native = np.concatenate([step["native_last_control"][side+"_arm_joint_state"]["position"] for side in SIDES])
            ref = packed(step["action"])
            for key, actual, expected in (("chunk",on_chunk,saved["fused_chunk_prefix"]),
                                          ("server",sent,packed(event["actions"][0])), ("client",sent,ref),
                                          ("native_arm",sent[ARM],native),
                                          ("gripper_difference",sent[[6,13]],zero[[6,13]])):
                err = float(np.max(np.abs(actual-expected)))
                assert np.isfinite(err) and err <= 1e-6, (layout,idx,key,err)
                max_err[key] = max(max_err[key],err)
            delta = sent[ARM].astype(float)-zero[ARM]
            joint = int(np.argmax(np.abs(delta)))
            q = packed(state)[ARM]
            wrist = wrist_frame(state[info["arm"]+"_ee_pose"])
            tip = wrist[:3,3] + wrist[:3,0]*.15757
            block = np.array(step["before"]["objects"]["t"])
            movement = np.array(step["after"]["objects"]["t"][:2])-block[:2]
            row = dict(layout=layout,step=idx,stage=STAGE[phase],phase=phase,logged_phase=info["phase"],
                       active_arm=info["arm"],peak_joint=f"{SIDES[joint//6]}_J{joint%6+1}",
                       abs_max_rad=abs(delta[joint]),signed_peak_rad=delta[joint],on_rad=sent[ARM][joint],
                       off_rad=zero[ARM][joint],on_step_amp_rad=float(np.max(abs(sent[ARM]-q))),
                       tip_z_m=tip[2],tip_block_center_xy_mm=1000*np.linalg.norm(tip[:2]-block[:2]),
                       block_moved_xy_mm=1000*np.linalg.norm(movement))
            for j,diff in enumerate(delta):
                row[f"delta_{SIDES[j//6]}_J{j%6+1}"] = float(diff)
            out.append(row)
    return out, dict(source=str(run_dir.relative_to(ROOT)),steps=len(out),decoded_rgb_sets=image_sets,
                     max_errors=max_err, actions_sha256=sha(run_dir/"server/action_events.jsonl"),
                     observations_sha256=sha(run_dir/"server/observation_events.jsonl"),client_sha256=sha(run_dir/"client/result.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    with np.load(HEAD, allow_pickle=False) as archive:
        model = dict(archive)
    assert str(model["skill_mode"])=="diverse"
    old = {r["layout"]:ROOT/r["source"] for r in load(OLD)["rows"]}
    carried = load(EXTENDED/"summary.json")["carried_forward"]
    rows, sources = [], {}
    for layout in LAYOUTS:
        run_dir = old[layout] if layout in carried else EXTENDED/f"layout_{layout}"
        data, sources[layout] = replay(layout,run_dir,model)
        rows.extend(data)
        print("verified",layout,len(data),sources[layout]["max_errors"],flush=True)
    with (args.output/"steps.csv").open("x") as fp:
        writer = csv.DictWriter(fp,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    peak = max(rows,key=lambda r:r["abs_max_rad"])
    stats = {}
    for stage in ("approach","push","retract","rest"):
        group = [r for r in rows if r["stage"]==stage]
        values = [r["abs_max_rad"] for r in group]
        stats[stage] = dict(steps=len(values),median=float(np.median(values)),p95=float(np.quantile(values,.95)),
                            peak=max(values), near_global_peak=sum(v >= peak["abs_max_rad"]-1e-6 for v in values))
    summary = dict(scope="counterfactual on five fixed published trajectories",sources=sources,stages=stats,
                   peak=peak,head_sha256=sha(HEAD),urdf_sha256=sha(URDF),
                   implementation_sha256=sha(EXP/"fixed_layout92_act_v1/push_skill_policy.py"),
                   plan_sha256=sha(EXP/"act_prior_ablation_v1/FROZEN_PLAN.md"))
    (args.output/"summary.json").write_text(json.dumps(summary,indent=2,default=float)+"\n")
    print(stats,peak,flush=True)


if __name__ == "__main__":
    main()
