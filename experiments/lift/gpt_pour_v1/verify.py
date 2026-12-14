"""Replay a complete or early-stopped MovingPour trial, including physics substeps."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

import run


def verify_config(root):
    config = json.loads((root / "config.json").read_text())
    expected = dict(task="MovingPour", seed=run.SEED, H=run.H, steps=run.STEPS, hz=20)
    for key, value in expected.items():
        if config[key] != value:
            raise ValueError(f"Unexpected {key}: {config[key]} (expected {value})")
    for name in ("run.py", "score.py", "scene.py"):
        source = Path(run.__file__).with_name(name)
        if hashlib.sha256(source.read_bytes()).hexdigest() != config["sources"][name]:
            raise ValueError(f"{name} differs from the recorded experiment")


class FloorAudit:
    """Track the lowest point on each sphere while it contacts the bin floor."""

    def __init__(self, metrics, trace=False):
        self.metrics = metrics
        sim = metrics.sim
        self.base = sim.model.geom_name2id("receiver_base")
        self.table = sim.model.geom_name2id("table_collision")
        self.trace = [] if trace else None
        self.rows = [dict(floor_ticks=0, table_ticks=0, simultaneous_ticks=0,
                          peak_penetration_mm=None) for _ in metrics.marble]
        self.step = sim.step
        sim.step = self.sample

    def sample(self):
        self.step()
        metrics = self.metrics
        data, model = metrics.sim.data, metrics.sim.model
        surface = data.geom_xpos[self.base, 2] + model.geom_size[self.base, 2]
        table_top = data.geom_xpos[self.table, 2] + model.geom_size[self.table, 2]
        floor, table = set(), set()
        for contact in data.contact[:data.ncon]:
            a, b = int(contact.geom1), int(contact.geom2)
            if b in metrics.ball_geom:
                a, b = b, a
            if a in metrics.ball_geom:
                if b == self.base:
                    floor.add(a)
                if b == self.table:
                    table.add(a)
        if self.trace is not None:
            center = data.body_xpos[metrics.receiver]
            for ball, i in metrics.ball_geom.items():
                x, y, z = data.geom_xpos[ball]
                bottom = z - model.geom_size[ball, 0]
                self.trace.append(dict(tick=metrics.ticks, ball=i,
                                       dx_mm=(x-center[0])*1000, dy_mm=(y-center[1])*1000,
                                       floor_gap_mm=(bottom-surface)*1000,
                                       table_gap_mm=(bottom-table_top)*1000,
                                       floor_touch=int(ball in floor), table_touch=int(ball in table)))
        for ball in floor | table:
            row = self.rows[metrics.ball_geom[ball]]
            row["floor_ticks"] += ball in floor
            row["table_ticks"] += ball in table
            row["simultaneous_ticks"] += ball in floor and ball in table
            if ball in table:
                row.setdefault("first_table_tick", metrics.ticks)
                row["last_table_tick"] = metrics.ticks
            if ball in floor:
                bottom = data.geom_xpos[ball, 2] - model.geom_size[ball, 0]
                depth = float(1000 * (surface - bottom))
                if row["peak_penetration_mm"] is None or row["peak_penetration_mm"] < depth:
                    row.update(peak_penetration_mm=depth, peak_tick=metrics.ticks,
                               table_clearance_mm=float(1000 * (bottom - table_top)))


def verify(root, audit_path=None, trace_path=None):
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
        if audit_path or trace_path:
            audit = FloorAudit(metrics, trace=bool(trace_path))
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
    if audit_path:
        with audit_path.open("x") as stream:
            json.dump(audit.rows, stream, indent=2)
        print(audit.rows)
    if trace_path:
        with trace_path.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["tick", "ball", "dx_mm", "dy_mm", "floor_gap_mm",
                                                        "table_gap_mm", "floor_touch", "table_touch"])
            writer.writeheader()
            writer.writerows(audit.trace)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--audit", type=Path, help="Write per-ball contact and penetration data")
    parser.add_argument("--trace", type=Path, help="Write every physics sample in receiver coordinates")
    args = parser.parse_args()
    verify(args.episode, args.audit, args.trace)
