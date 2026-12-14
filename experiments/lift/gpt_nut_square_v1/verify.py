"""Replay the recorded actions without cameras and check every control step."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

import run
from mlpj.lift.eval.gpt_action_interface import parse_block


def verify(root):
    config = json.loads((root / "config.json").read_text())
    if config["source_sha256"] != hashlib.sha256(Path(run.__file__).read_bytes()).hexdigest():
        raise ValueError("run.py differs from the recorded experiment")
    initial = np.load(root / "initial.npy")
    states = [json.loads(line) for line in (root / "states.jsonl").read_text().splitlines()]
    with (root / "steps.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    actions = []
    for line in (root / "decisions.jsonl").read_text().splitlines():
        _, block = parse_block(line, len(actions), run.H)
        actions.extend(block)
    if len(actions) != run.STEPS or len(rows) != run.STEPS + 1 or len(states) != len(rows):
        raise ValueError("Incomplete episode")

    env = run.create(False)
    try:
        env.reset()
        # Require the seeded reset to match. Never use recorded states to correct the rollout.
        np.testing.assert_array_equal(env.sim.get_state().flatten(), initial)
        for step, action in enumerate([None, *actions]):
            if action is not None:
                _, _, done, _ = env.step(action)
                if done:
                    raise ValueError(f"Premature termination at step {step}")
            if states[step]["step"] != step:
                raise ValueError(f"State out of order at step {step}")
            np.testing.assert_array_equal(env.sim.get_state().flatten(), states[step]["sim_state"],
                                          err_msg=f"Physics mismatch at step {step}")
            actual = run.measure(env, step, 0.0 if action is None else action[6])
            expected = {key: float(value) for key, value in rows[step].items()}
            if actual != expected:
                raise ValueError(f"Measurement mismatch at step {step}: {actual} vs {expected}")
    finally:
        env.close()
    print(f"Matched {len(states)} states and measurement rows including the initial state.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    verify(parser.parse_args().episode)
