"""Compare two restorations against the uninterrupted reference and each other."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np


def load(path):
    client = json.loads((path / "client/result.json").read_text())
    assert client["ok"] and (path / "verified.json").is_file()
    events = [json.loads(line) for line in (path / "server/action_events.jsonl").read_text().splitlines()]
    samples = []
    for row,event in zip(client["steps"], events, strict=True):
        assert row["action_index"] == event["request_index"] == len(samples)+1
        skill = event["components"]["push_skill"]
        samples.append((row["action"], skill["phase"], row["after"]["objects"]["t"], row["coverage"]["coverage"]))
    assert len(samples) == 127
    return samples


def pair(a, b):
    rows = []
    for i, (left, right) in enumerate(zip(a,b,strict=True),1):
        act, phase, pose, cov = left
        other, phase2, pose2, cov2 = right
        delta = max(float(np.max(np.abs(np.subtract(act[k], other[k])))) for k in act)
        q, r = np.asarray(pose[3:]), np.asarray(pose2[3:])
        cosine = abs(q @ r) / (np.linalg.norm(q)*np.linalg.norm(r))
        rows.append(dict(i=i, cmd=delta, phase=phase, phase2=phase2,
                         mm=float(1000*np.linalg.norm(np.subtract(pose[:3],pose2[:3]))),
                         degrees=float(2*np.degrees(np.arccos(np.clip(cosine,0,1)))), coverage=abs(cov-cov2)))
    win = rows[95:]
    metrics = dict(prefix=max(r["cmd"] for r in rows[:95]), first=win[0]["cmd"],
                   phase_mismatches=sum(r["phase"]!=r["phase2"] for r in win))
    metrics.update({k:max(r[k] for r in win) for k in ("mm","degrees","coverage")})
    metrics["passed"] = (metrics["prefix"]<=1e-6 and metrics["first"]<=1e-6 and
                         metrics["phase_mismatches"]==0 and metrics["mm"]<=1 and
                         metrics["degrees"]<=.5 and metrics["coverage"]<=.005)
    return metrics, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("suite",type=Path)
    suite = parser.parse_args().suite
    names = ("reference","restore1","restore2")
    samples = {n:load(suite/n) for n in names}
    summary = {}
    details = {}
    for a,b in combinations(names,2):
        summary[a+"_"+b], details[a+"_"+b] = pair(samples[a],samples[b])
    for filename, record in (("fidelity.json",summary),("step_errors.json",details)):
        with (suite/filename).open("x") as f:
            json.dump(record,f,indent=2,allow_nan=False)
    print(json.dumps(summary,indent=2))
