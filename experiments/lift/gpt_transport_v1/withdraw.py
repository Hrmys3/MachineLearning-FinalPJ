"""Test a preselected withdrawal after replaying the original 280 steps exactly."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

import run
from contacts import Contacts

PREFIX = 280
# One world-frame OSC command per five ticks. The right fingers stay open.
WITHDRAW = [
    [0, -.28, 0, .07, 0, 0],
    [-.025, -.51, .425, .185, 0, 0],
    [.05, -.42, .93, .08, .02, 0],
    [.26, -.65, 1, -.1, 0, 0],
    [.63, -.6, .9, -.22, .034, 0],
    [.9, -.58, .51, -.03, .09, .046],
    [.87, -.56, .15, .01, .073, .025],
    [.245, -.21, .033, 0, .01, 0],
]


def experiment(source, output):
    config = json.loads((source / "config.json").read_text())
    if config["source_sha256"] != hashlib.sha256(Path(run.__file__).read_bytes()).hexdigest():
        raise ValueError("Original run.py required")
    trajectory = (source / "decisions.jsonl").read_bytes()
    blocks = [run.parse_block(line, i * run.H) for i, line in enumerate(trajectory.splitlines())]
    states = [json.loads(line) for line in (source / "states.jsonl").read_text().splitlines()]
    if len(blocks) * run.H != run.STEPS or len(states) != run.STEPS + 1:
        raise ValueError("Incomplete original trajectory")
    config.update(variant="offline_withdrawal", matched_prefix=PREFIX, views=[], cameras={},
                  parent_decisions_sha256=hashlib.sha256(trajectory).hexdigest(),
                  variant_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    output.mkdir(parents=True, exist_ok=False)
    env = run.create(False)
    rows = []
    try:
        obs = env.reset()
        contacts = Contacts(env)
        env.sim.step = contacts.step
        initial = env.sim.get_state().flatten()
        np.testing.assert_array_equal(initial, np.load(source / "initial.npy", allow_pickle=False))
        np.save(output / "initial.npy", initial)
        with (output / "steps.csv").open("x", newline="") as steps, \
                (output / "states.jsonl").open("x") as log, \
                (output / "decisions.jsonl").open("x") as actions:
            for step in range(run.STEPS + 1):
                if step:
                    obs, _, done, _ = env.step(block[(step - 1) % run.H])
                    if done:
                        raise ValueError(f"Premature stop at {step}")
                state = env.sim.get_state().flatten()
                if step <= PREFIX:
                    np.testing.assert_array_equal(state, states[step]["sim_state"])
                arms = [dict(pos=obs[f"robot{i}_eef_pos"].tolist(), quat=obs[f"robot{i}_eef_quat"].tolist(),
                             fingers=obs[f"robot{i}_gripper_qpos"].tolist()) for i in range(2)]
                log.write(json.dumps(dict(step=step, arms=arms, sim_state=state.tolist())) + "\n")
                row = run.measure(env, step)
                if step == 0:
                    writer = csv.DictWriter(steps, fieldnames=list(row))
                    writer.writeheader()
                rows.append(row)
                writer.writerow(row)
                if step == run.STEPS or step % run.H:
                    continue
                intent, block = blocks[step // run.H]
                if step >= PREFIX:
                    index = (step - PREFIX) // run.H
                    command = WITHDRAW[index] if index < len(WITHDRAW) else [0] * 6
                    block[:, 7:] = [*command, -1]
                    intent = "调整右臂撤离路径" if index < len(WITHDRAW) else "保持撤离姿态"
                record = json.dumps(dict(step_before=step, intent=intent, actions=block.tolist()),
                                    ensure_ascii=False)
                run.parse_block(record, step)
                actions.write(record + "\n")
        report = contacts.report(run.STEPS)
    finally:
        env.close()
    for name, obj in (("config", config), ("result", run.summarize(rows)), ("substeps", report)):
        (output / f"{name}.json").write_text(json.dumps(obj, indent=2))
    print(f"Matched steps 0–{PREFIX}. Saved withdrawal trial to {output}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    experiment(args.episode, args.output)
