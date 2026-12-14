"""Evaluate a frozen 14-channel action sequence without fetching object observations."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import mujoco
import numpy as np
import robosuite

from motion import plan, REFERENCE
from scene import SEED, STEPS, create, controller_spec, AMPLITUDE, OMEGA, CROSS, CENTERS
from score import Metrics


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(actions):
    if actions.shape != (STEPS, 14) or not np.isfinite(actions).all() or np.max(np.abs(actions)) > 1:
        raise ValueError(f"Expected {STEPS} by 14 finite actions within [-1, 1]")


def freeze(root, env, actions, label, uniform):
    root.mkdir(parents=True, exist_ok=False)
    source = root / "source"
    source.mkdir()
    for name in ("scene.py", "score.py", "run.py", "motion.py"):
        shutil.copyfile(Path(__file__).with_name(name), source / name)
    shutil.copyfile(REFERENCE, source / REFERENCE.name)
    (root / "actions.json").write_text(json.dumps(actions.tolist(), allow_nan=False))
    np.save(root / "initial.npy", env.sim.get_state().flatten())
    mujoco.mj_saveModel(env.sim.model._model, str(root / "model.mjb"))
    (root / "model.xml").write_text(env.sim.model.get_xml())
    config = dict(task="ColorPour", seed=SEED, steps=STEPS, hz=20, plan=label,
                  uniform=uniform, rolling=env.rolling, omega=OMEGA, amplitude=AMPLITUDE,
                  centers=CENTERS, crossing=CROSS, controller=controller_spec(),
                  robosuite=robosuite.__version__, mujoco=mujoco.__version__,
                  commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  hashes={str(p.relative_to(root)): digest(p) for p in root.rglob("*") if p.is_file()})
    (root / "config.json").write_text(json.dumps(config, indent=2))


def snapshot(env, obs, step):
    arms = [{k: obs[f"robot{i}_{k}"].tolist() for k in ("eef_pos", "eef_quat", "gripper_qpos")}
            for i in (0, 1)]
    return dict(step=step, arms=arms, sim_state=env.sim.get_state().flatten().tolist())


def run(root, actions, label, uniform):
    check(actions)
    if root.exists():
        raise FileExistsError(root)
    env = create(uniform)
    try:
        obs = env.reset()
        freeze(root, env, actions, label, uniform)
        metrics = Metrics(env)
        rows = []
        with (root / "steps.csv").open("x", newline="") as log, (root / "states.jsonl").open("x") as states:
            for step in range(STEPS+1):
                if step:
                    obs, _, done, _ = env.step(actions[step-1])
                    if done:
                        raise RuntimeError(f"Premature termination at {step}")
                row = metrics.measure(step)
                if not step:
                    writer = csv.DictWriter(log, fieldnames=list(row))
                    writer.writeheader()
                rows.append(row)
                writer.writerow(row)
                states.write(json.dumps(snapshot(env, obs, step), allow_nan=False)+"\n")
                if step%20 == 0:
                    states.flush()
                    log.flush()
                    print(f"{step}/{STEPS}", flush=True)
        result = metrics.summary(rows)
        (root / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        print(result)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--uniform", action="store_true", help="Use the same low rolling resistance for all balls")
    parser.add_argument("--profile", choices=["timed", "fast", "low"], default="timed")
    args = parser.parse_args()
    run(args.output, plan(args.profile), args.profile, args.uniform)
