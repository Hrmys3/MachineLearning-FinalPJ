"""Replay TwoArmTransport without cameras and verify the trajectory and final report."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

import run
from contacts import Contacts


def verify(root, substeps=None):
    config = json.loads((root / "config.json").read_text())
    if config["source_sha256"] != hashlib.sha256(Path(run.__file__).read_bytes()).hexdigest():
        raise ValueError("run.py differs from the recorded experiment")
    if (config["task"], config["steps"], config["H"]) != (run.TASK, run.STEPS, run.H):
        raise ValueError("TwoArmTransport task or control budget mismatch")

    actions = []
    with (root / "decisions.jsonl").open() as decisions:
        for line in decisions:
            _, block = run.parse_block(line, len(actions))
            if np.shape(block) != (run.H, 14):
                raise ValueError(f"Expected a {run.H} by 14 action block after step {len(actions)}")
            actions.extend(block)
    states = [json.loads(line) for line in (root / "states.jsonl").read_text().splitlines()]
    with (root / "steps.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        rows = list(reader)
    if len(actions) != run.STEPS or len(states) != run.STEPS + 1 or len(rows) != len(states):
        raise ValueError("Expected a complete episode including the initial state")

    result = json.loads((root / "result.json").read_text())
    initial = np.load(root / "initial.npy", allow_pickle=False)
    measurements = []
    env = run.create(False)
    try:
        env.reset()
        if substeps:
            contacts = Contacts(env)
            env.sim.step = contacts.step
        # Compare the seeded reset, then advance exclusively with the recorded commands.
        np.testing.assert_array_equal(env.sim.get_state().flatten(), initial)
        for step, action in enumerate([None, *actions]):
            if action is not None:
                _, _, done, _ = env.step(action)
                if done:
                    raise ValueError(f"Premature termination at step {step}")
            if states[step]["step"] != step or int(rows[step]["step"]) != step:
                raise ValueError(f"Missing or out-of-order record at step {step}")
            np.testing.assert_array_equal(
                env.sim.get_state().flatten(), states[step]["sim_state"],
                err_msg=f"Physics mismatch at step {step}",
            )
            actual = run.measure(env, step)
            if columns != list(actual):
                raise ValueError(f"Unexpected measurement columns at step {step}")
            expected = {key: "" if value is None else str(value) for key, value in actual.items()}
            if rows[step] != expected:
                raise ValueError(f"Measurement mismatch at step {step}: {rows[step]} vs {expected}")
            measurements.append(actual)
        if substeps:
            report = contacts.report(run.STEPS)
    finally:
        env.close()

    summary = run.summarize(measurements)
    if json.dumps(summary, sort_keys=True) != json.dumps(result, sort_keys=True):
        raise ValueError(f"result.json differs from replay summary: {result} vs {summary}")
    if substeps:
        with substeps.open("x") as stream:
            json.dump(report, stream, indent=2)
    print(f"Matched {len(states)} states and measurement rows including reset, plus result.json.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--substeps", type=Path, help="New JSON file for physics contact intervals")
    args = parser.parse_args()
    verify(args.episode, args.substeps)
