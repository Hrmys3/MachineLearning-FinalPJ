"""Replay TwoArmPegInHole actions without cameras and compare every state and CSV field."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

import run


def verify(root, substeps=None):
    config = json.loads((root / "config.json").read_text())
    if config["source_sha256"] != hashlib.sha256(Path(run.__file__).read_bytes()).hexdigest():
        raise ValueError("run.py differs from the recorded experiment")
    if (config["task"], config["steps"], config["H"]) != ("TwoArmPegInHole", run.STEPS, run.H):
        raise ValueError("TwoArmPegInHole task or control budget mismatch")

    actions = []
    with (root / "decisions.jsonl").open() as decisions:
        for line in decisions:
            _, block = run.parse_block(line, len(actions))
            if np.shape(block) != (run.H, 12):
                raise ValueError(f"Expected a {run.H} by 12 action block after step {len(actions)}")
            actions.extend(block)
    states = [json.loads(line) for line in (root / "states.jsonl").read_text().splitlines()]
    with (root / "steps.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        rows = list(reader)
    if len(actions) != run.STEPS or len(states) != run.STEPS + 1 or len(rows) != len(states):
        raise ValueError("Expected a complete episode including the initial state")

    initial = np.load(root / "initial.npy", allow_pickle=False)
    env = run.create(False)
    try:
        env.reset()
        counts = {"substeps": 0, "peg_plate_contact_substeps": 0}
        if substeps:
            # With lite_physics=False robosuite calls sim.step once per physics tick.
            sim_step = env.sim.step
            peg = {env.sim.model.geom_name2id(g) for g in env.peg.contact_geoms}
            plate = {env.sim.model.geom_name2id(g) for g in env.hole.contact_geoms}

            def checked_step():
                sim_step()
                data = env.sim.data
                counts["substeps"] += 1
                counts["peg_plate_contact_substeps"] += int(any(
                    (c.geom1 in peg and c.geom2 in plate) or (c.geom2 in peg and c.geom1 in plate)
                    for c in data.contact[:data.ncon]
                ))

            env.sim.step = checked_step
        # Use the recorded state only for comparison, including at the seeded reset.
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
            # csv.DictWriter maps None to an empty cell and stringifies all other values.
            expected = {key: "" if value is None else str(value) for key, value in actual.items()}
            if rows[step] != expected:
                raise ValueError(f"Measurement mismatch at step {step}: {rows[step]} vs {expected}")
        if substeps:
            if counts["substeps"] != run.STEPS * int(env.control_timestep / env.model_timestep):
                raise ValueError("Incomplete substep sampling")
            counts["timestep_s"] = env.model_timestep
            with substeps.open("x") as stream:
                json.dump(counts, stream, indent=2)
            print(counts)
    finally:
        env.close()
    print(f"Matched {len(states)} states and measurement rows including the initial state.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--substeps", type=Path, help="New JSON file for physics contact counts")
    args = parser.parse_args()
    verify(args.episode, args.substeps)
