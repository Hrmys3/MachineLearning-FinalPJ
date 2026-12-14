"""Replay ToolHang without cameras and verify every logged state and measurement."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

import run
from mlpj.lift.eval.gpt_action_interface import parse_block


# The first trial stored the perpendicular distance in metres under an mm label.
FIRST_TRIAL = "2b12eb61f526f0002b20a17368b063182c5637225a68ee5ed8ec67c10bba6354"


def verify(root, diagnostics=None):
    config = json.loads((root / "config.json").read_text())
    original = config["source_sha256"] == FIRST_TRIAL
    source = root / "run_snapshot.py" if original else Path(run.__file__)
    if config["source_sha256"] != hashlib.sha256(source.read_bytes()).hexdigest():
        raise ValueError("run.py differs from the recorded experiment")
    if (config["task"], config["steps"], config["H"]) != ("ToolHang", run.STEPS, run.H):
        raise ValueError("ToolHang task or control budget mismatch")
    actions = []
    with (root / "decisions.jsonl").open() as decisions:
        for line in decisions:
            _, block = parse_block(line, len(actions), run.H)
            actions.extend(block)
    states = [json.loads(line) for line in (root / "states.jsonl").read_text().splitlines()]
    with (root / "steps.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(actions) != run.STEPS or len(states) != run.STEPS + 1 or len(rows) != len(states):
        raise ValueError("Expected a complete episode including the initial state")

    initial = np.load(root / "initial.npy", allow_pickle=False)
    env = run.create(False)
    checked = []
    try:
        env.reset()
        # Check the seeded reset and let physics evolve solely from the recorded actions.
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
            actual = run.measure(env, step, 0.0 if action is None else float(action[6]))
            checked.append(actual.copy())
            expected = {key: float(value) for key, value in rows[step].items()}
            if original:
                expected["hole_axis_error_mm"] *= 1000
                for key in ("insertion_mm", "ring_on_bar", "ring_on_end"):
                    del actual[key]
            if actual != expected:
                raise ValueError(f"Measurement mismatch at step {step}: {actual} vs {expected}")
    finally:
        env.close()
    if diagnostics:
        with diagnostics.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(checked[0]))
            writer.writeheader()
            writer.writerows(checked)
    print(f"Matched {len(states)} states and measurement rows including the initial state.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--diagnostics", type=Path, help="New CSV for verified measurements in mm")
    args = parser.parse_args()
    verify(args.episode, args.diagnostics)
