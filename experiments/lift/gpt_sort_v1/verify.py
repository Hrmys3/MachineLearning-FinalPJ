"""Reset and replay a ColorPour trial. Recorded states never drive the robots."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from run import check, digest, snapshot
from motion import REFERENCE, plan
from scene import SEED, STEPS, create, controller_spec
from score import Metrics


def verify(root):
    config = json.loads((root / "config.json").read_text())
    for key, expected in dict(task="ColorPour", seed=SEED, steps=STEPS, hz=20, controller=controller_spec()).items():
        if config[key] != expected:
            raise ValueError(f"Incompatible {key}")
    for name in ("scene.py", "run.py", "score.py", "motion.py", REFERENCE.name):
        src = REFERENCE if name == REFERENCE.name else Path(__file__).with_name(name)
        recorded = config["hashes"]["source/"+name]
        if digest(src) != recorded or digest(root / "source" / name) != recorded:
            raise ValueError(f"Source mismatch for {name}")
    for name in ("model.mjb", "actions.json", "model.xml", "initial.npy"):
        if digest(root / name) != config["hashes"][name]:
            raise ValueError(f"Input mismatch for {name}")
    actions = np.asarray(json.loads((root / "actions.json").read_text()), dtype=float)
    check(actions)
    np.testing.assert_array_equal(actions, plan(config["plan"]))
    initial = np.load(root / "initial.npy", allow_pickle=False)
    states = list(map(json.loads, (root / "states.jsonl").read_text().splitlines()))
    with (root / "steps.csv").open(newline="") as log:
        rows = list(csv.DictReader(log))
    if len(states) != STEPS+1 or len(rows) != len(states):
        raise ValueError("Missing or extra rows")
    env = create(config["uniform"])
    try:
        obs = env.reset()
        np.testing.assert_array_equal(env.sim.get_state().flatten(), initial)
        np.testing.assert_array_equal(env.rolling, config["rolling"])
        metrics = Metrics(env)
        replay = []
        for step, expected in enumerate(states):
            if step:
                obs, _, done, _ = env.step(actions[step-1])
                if done:
                    raise ValueError(f"Premature termination at {step}")
            row = metrics.measure(step)
            if expected != snapshot(env, obs, step):
                raise ValueError(f"Physics or robot observations changed at step {step}")
            if {k: "" if v is None else str(v) for k, v in row.items()} != rows[step]:
                raise ValueError(f"Metrics changed at step {step}")
            replay.append(row)
        result = metrics.summary(replay)
        if result != json.loads((root / "result.json").read_text()):
            raise ValueError("Summary mismatch")
        print(f"Verified {len(replay)} states, observations, measurements and {metrics.ticks} physics ticks.")
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    verify(parser.parse_args().episode)
