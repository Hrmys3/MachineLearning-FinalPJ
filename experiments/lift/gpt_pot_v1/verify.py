"""Replay a complete or early-stopped PotCarry trial, including physics substeps."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

import run


def verify_config(root):
    config = json.loads((root / "config.json").read_text())
    expected = dict(task="PotCarry", seed=run.SEED, H=run.H, steps=run.STEPS, hz=20)
    for key, value in expected.items():
        if config[key] != value:
            raise ValueError(f"Unexpected {key}: {config[key]} (expected {value})")
    for name in ("run.py", "score.py", "scene.py"):
        source = Path(run.__file__).with_name(name)
        if hashlib.sha256(source.read_bytes()).hexdigest() != config["sources"][name]:
            raise ValueError(f"{name} differs from the recorded experiment")


def verify(root):
    verify_config(root)
    actions = []
    with (root / "decisions.jsonl").open() as decisions:
        for line in decisions:
            _, block = run.parse_block(line, len(actions))
            actions.extend(block)
    states = [json.loads(line) for line in (root / "states.jsonl").read_text().splitlines()]
    with (root / "steps.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        rows = list(reader)
    # A failed trial can finish on a block boundary before the step budget.
    steps = len(actions)
    if steps > run.STEPS or steps % run.H or len(rows) != steps + 1 or len(states) != len(rows):
        raise ValueError("Expected complete action blocks and one state and CSV row per step including reset")

    result = json.loads((root / "result.json").read_text())
    initial = np.load(root / "initial.npy", allow_pickle=False)
    measurements = []
    env = run.create()
    try:
        obs = env.reset()
        metrics = run.Metrics(env)
        # Compare against the seeded reset without feeding recorded states into the simulation.
        np.testing.assert_array_equal(env.sim.get_state().flatten(), initial)
        for step, action in enumerate([None, *actions]):
            if action is not None:
                obs, _, done, _ = env.step(action)
                if done and step < steps:
                    raise ValueError(f"Simulation ended before the recorded trajectory at step {step}")
            actual = metrics.measure(step)
            state = states[step]
            np.testing.assert_array_equal(
                env.sim.get_state().flatten(), state["sim_state"],
                err_msg=f"Physics mismatch at step {step}",
            )
            if run.proprio(obs, step) != {"step": state["step"], "arms": state["arms"]}:
                raise ValueError(f"Proprioception mismatch at step {step}")
            expected = {key: "" if value is None else str(value) for key, value in actual.items()}
            if columns != list(actual) or rows[step] != expected:
                raise ValueError(f"Measurement mismatch at step {step}: {rows[step]} vs {expected}")
            measurements.append(actual)
        summary = metrics.summary(measurements)
    finally:
        env.close()

    if json.dumps(summary, sort_keys=True) != json.dumps(result, sort_keys=True):
        raise ValueError(f"result.json differs from replay summary: {result} vs {summary}")
    print(f"Verified {steps}/{run.STEPS} steps, reset, arm observations, measurements and result.json.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    verify(parser.parse_args().episode)
