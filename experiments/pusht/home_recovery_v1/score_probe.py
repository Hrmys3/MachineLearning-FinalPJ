"""Measure entry, visual evidence, and post-retraction changes on a verified run."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "retract_yaw_v1"))
from score import measure, point

HEAD = Path("outputs/pusht/train/multilayout_diverse_v1/head.npz")


def summarize(run):
    verification = json.loads((run / "verified.json").read_text())
    with HEAD.open("rb") as fp:
        assert hashlib.file_digest(fp, "sha256").hexdigest() == verification["head_sha256"]
    with np.load(HEAD) as weights:
        pushes = measure(run, weights["push_bank"])["segments"]
    pushes = {push["stroke"]: push for push in pushes}
    result = json.loads((run / "client/result.json").read_text())
    enabled = json.loads((run / "server/protocol.json").read_text()).get("recover_home", False)
    visits = []
    phase = "observe"
    with (run / "server/action_events.jsonl").open() as events:
        for step, line in zip(result["steps"], events, strict=True):
            event = json.loads(line)
            index = step["action_index"]
            assert index == event["request_index"] == event["model_t_before"] + 1
            skill = event["components"]["push_skill"]
            signal = skill.get("home_recovery")
            if phase != "home" and skill["phase"] == "home":
                visits.append(dict(entry=index, last_home_step=index, checks=0,
                                   trusted_wrist=0, wrist_below_threshold=0, longest_streak=0,
                                   fused_would_push=0, trigger=None))
            if skill["phase"] == "home":
                visits[-1]["last_home_step"] = index
            if enabled and phase == "home" and event["model_t_before"] % 4 == 0:
                assert signal is not None
            if signal is not None:
                assert enabled and phase == "home"
                visit = visits[-1]
                visit["checks"] += 1
                cov = signal["right_wrist_coverage"]
                visit["trusted_wrist"] += int(cov is not None)
                visit["wrist_below_threshold"] += int(cov is not None and cov < .78)
                visit["longest_streak"] = max(visit["longest_streak"], signal["streak"])
                would_push = signal["full_center_m"] >= .0045 or signal["full_yaw_rad"] >= .095
                visit["fused_would_push"] += int(would_push and skill["score"][0] > .48)
                if signal["triggered"]:
                    assert skill["phase"] != "home" and signal["streak"] >= 3
                    push = pushes.get(skill["strokes"])
                    before = result["steps"][index-2]["coverage"]["coverage"]
                    entry_pose = point(step["before"], before)
                    visit["trigger"] = dict(step=index, arm=skill["arm"], template=skill["mode"],
                                            center_mm=entry_pose["center_mm"], yaw_deg=entry_pose["yaw_deg"],
                                            coverage=before, visual_signal=signal, next_push=push)
            phase = skill["phase"]
    return dict(verified=str(run/"verified.json"), enabled=enabled, steps=verification["steps"],
                termination=result["termination_reason"], sustained=verification["sustained"],
                native=verification["native"], final_coverage=verification["final_coverage"],
                peak_coverage=verification["max_coverage"], home_visits=visits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    stats = summarize(args.run)
    report = json.dumps(stats, ensure_ascii=False, indent=2, allow_nan=False)
    if args.save:
        with args.save.open("x") as output:
            print(report, file=output)
    print(report)
