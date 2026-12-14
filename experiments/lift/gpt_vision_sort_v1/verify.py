"""Independently replay VisualSort decisions from pixels and physics from logged actions."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_source(root, hashes, name, current_code):
    key = "source/" + name
    if digest(root / key) != hashes[key]:
        raise ValueError(f"Damaged source snapshot for {name}")
    if digest(Path(__file__).with_name(name)) != hashes[key]:
        if not current_code:
            raise ValueError(f"Source mismatch for {name}. Use --current-code to test replay compatibility.")
        print(f"{name} changed. Testing current code against recorded data, keeping all equality checks.")


def read_rows(path, count):
    with path.open() as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows) != count:
        raise ValueError(f"Expected {count} records in {path.name}, got {len(rows)}")
    return rows


def verify_policy(root, mode, robots, decisions):
    # Keep this path usable without importing robosuite, run.py or the scene generator.
    from PIL import Image
    from controller import Policy

    paths = [f"frames/{step:04d}.png" for step in range(0, len(robots), 2)]
    if sorted(p.name for p in (root / "frames").glob("*.png")) != [Path(p).name for p in paths]:
        raise ValueError("Expected exactly one saved RGB frame at every even step")
    manifest = (root / "frames.sha256").read_text().splitlines()
    if len(manifest) != len(paths):
        raise ValueError("Missing or extra entries in frames.sha256")
    for name, line in zip(paths, manifest):
        if line != f"{digest(root / name)}  {name}":
            raise ValueError(f"Frame checksum mismatch for {name}")

    policy = Policy(mode)
    for step, expected in enumerate(decisions):
        rgb = None
        if step % 2 == 0:
            with Image.open(root / paths[step // 2]) as image:
                if image.mode != "RGB" or image.size != (320, 320):
                    raise ValueError(f"Unexpected camera format at step {step}")
                rgb = np.array(image)
        actual = policy.act(step, robots[step], rgb)
        if actual != expected:
            raise ValueError(f"Decision mismatch at step {step}: {actual} vs {expected}")
    print(f"Verified {len(paths)} RGB checksums and {len(decisions)} {mode} decisions from pixels and robot observations.")


def verify_physics(root, config, states, actions, current_code):
    import run
    import scene
    from score import Metrics

    if len(actions) != scene.STEPS:
        raise ValueError("Step budget differs from scene.STEPS")
    for name in ("scene.py", "score.py", "run.py"):
        check_source(root, config["hashes"], name, current_code)
    if config["controller"] != scene.controller_spec():
        raise ValueError("Controller configuration differs from the recorded experiment")
    for name in ("initial.npy", "model.xml", "model.mjb"):
        if run.digest(root / name) != config["hashes"][name]:
            raise ValueError(f"Input mismatch for {name}")

    with (root / "steps.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    if len(rows) != len(states):
        raise ValueError("Expected one measurement per state, including reset")
    initial = np.load(root / "initial.npy", allow_pickle=False)
    replay = []
    env = scene.create(config["seed"])
    try:
        obs = env.reset()
        if config["layout"] != env.params:
            raise ValueError("Seeded scene layout differs from the recorded experiment")
        np.testing.assert_array_equal(env.sim.get_state().flatten(), initial)
        metrics = Metrics(env)
        for step, state in enumerate(states):
            if step:
                obs, _, done, _ = env.step(actions[step - 1])
                if done:
                    raise ValueError(f"Premature termination at step {step}")
            if run.snapshot(obs, env, step) != state:
                raise ValueError(f"Physics or robot observation mismatch at step {step}")
            row = metrics.measure(step)
            expected = {k: "" if v is None else str(v) for k, v in row.items()}
            if reader.fieldnames != list(row) or expected != rows[step]:
                raise ValueError(f"Measurement mismatch at step {step}: {expected} vs {rows[step]}")
            replay.append(row)
        result = metrics.summary(replay)
        if result != json.loads((root / "result.json").read_text()):
            raise ValueError("result.json differs from the replay summary")
        print(f"Verified reset, {len(states)} states and measurements, {metrics.ticks} physics ticks and result.json.")
    finally:
        env.close()


def verify(root, *, policy_only=False, physics_only=False, current_code=False):
    config = json.loads((root / "config.json").read_text())
    steps = config["steps"]
    if config["task"] != "VisualSort" or config["hz"] != 20 or config["vision_hz"] != 10:
        raise ValueError("Invalid VisualSort protocol")
    if type(steps) is not int or steps <= 0:
        raise ValueError("Expected a positive integer step budget")
    states = read_rows(root / "states.jsonl", steps + 1)
    decisions = read_rows(root / "decisions.jsonl", steps)
    for step, state in enumerate(states):
        if state["step"] != step or set(state["robot"]) != {"pos", "quat", "fingers"}:
            raise ValueError(f"Invalid observation at step {step}")
    for step, decision in enumerate(decisions):
        if decision["step"] != step:
            raise ValueError(f"Decision index mismatch at step {step}")
    actions = np.asarray([d["action"] for d in decisions], dtype=float)
    if actions.shape != (steps, 7) or not np.isfinite(actions).all() or np.any(np.abs(actions) > 1):
        raise ValueError("Expected finite seven-dimensional actions in [-1, 1]")
    if not physics_only:
        check_source(root, config["hashes"], "controller.py", current_code)
        verify_policy(root, config["policy"], [s["robot"] for s in states], decisions)
    if not policy_only:
        verify_physics(root, config, states, actions, current_code)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--current-code", action="store_true",
                        help="Test changed local code against intact original snapshots, decisions and measurements")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--policy-only", action="store_true", help="Recompute decisions without simulation")
    mode.add_argument("--physics-only", action="store_true", help="Replay actions without reading RGB frames")
    args = parser.parse_args()
    verify(args.episode, policy_only=args.policy_only, physics_only=args.physics_only, current_code=args.current_code)
