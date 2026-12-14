"""Interactive dual-Panda carry. Online inputs are four images and proprioception."""
import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

import mujoco
import numpy as np
import robosuite
from PIL import Image

from render import Camera
from scene import GOAL, H, SEED, START, STEPS, VIEWS, WALL, controller_spec, create
from score import Metrics


def parse_block(line, step):
    record = json.loads(line)
    if not isinstance(record, dict) or record.get("step_before") != step:
        raise ValueError("step_before must match current step")
    intent = record.get("intent")
    actions = np.asarray(record.get("actions"))
    if not isinstance(intent, str) or not intent.strip():
        raise ValueError("Missing intent")
    if actions.shape != (H, 14) or actions.dtype.kind not in "iuf":
        raise ValueError("Expected five rows with seven commands per robot")
    if not np.isfinite(actions).all() or np.any(np.abs(actions) > 1):
        raise ValueError("Commands must be finite and within [-1, 1]")
    return intent, actions.astype(float)


def read_decision(env, step, stream):
    paused = env.sim.get_state().flatten().copy()
    started = time.monotonic()
    rejected = 0
    while True:
        try:
            line = input()
            if line == "stop":
                return None
            intent, actions = parse_block(line, step)
            break
        except ValueError as error:
            rejected += 1
            print(f"Rejected: {error}", flush=True)
    np.testing.assert_array_equal(env.sim.get_state().flatten(), paused)
    record = dict(step_before=step, actions=actions.tolist(), intent=intent,
                  wait_seconds=time.monotonic()-started, invalid_attempts=rejected)
    stream.write(json.dumps(record, ensure_ascii=False)+"\n")
    stream.flush()
    return actions


def proprio(obs, step):
    arms = [dict(pos=obs[f"robot{i}_eef_pos"].tolist(), quat=obs[f"robot{i}_eef_quat"].tolist(),
                 fingers=obs[f"robot{i}_gripper_qpos"].tolist()) for i in range(2)]
    return dict(step=step, arms=arms)


def freeze(env, root):
    (root / "frames").mkdir()
    (root / "source").mkdir()
    hashes = {}
    for name in ("run.py", "score.py", "scene.py", "render.py"):
        source = Path(__file__).with_name(name)
        shutil.copyfile(source, root / "source" / name)
        hashes[name] = hashlib.sha256(source.read_bytes()).hexdigest()
    config = dict(task="PotCarry", seed=SEED, hz=20, H=H, steps=STEPS, controller=controller_spec(),
                  start_x=START, goal_x=GOAL, hurdle_height=WALL, cameras=VIEWS,
                  robosuite=robosuite.__version__, mujoco=mujoco.__version__, sources=hashes,
                  commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    (root / "config.json").write_text(json.dumps(config, indent=2))
    np.save(root / "initial.npy", env.sim.get_state().flatten())
    (root / "model.xml").write_text(env.sim.model.get_xml())
    mujoco.mj_saveModel(env.sim.model._model, str(root / "model.mjb"))


def trial(env, root, camera):
    obs = env.reset()
    freeze(env, root)
    metrics = Metrics(env)
    frames, rows = [], []
    with (root / "steps.csv").open("x", newline="") as stream, \
            (root / "states.jsonl").open("x") as states, (root / "decisions.jsonl").open("x") as log:
        for step in range(STEPS + 1):
            if step:
                obs, _, done, _ = env.step(actions[(step-1) % H])
                if done:
                    raise RuntimeError("Premature termination")
            row = metrics.measure(step)
            if not step:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            rows.append(row)
            writer.writerow(row)
            state = proprio(obs, step)
            raw = env.sim.get_state().flatten()
            states.write(json.dumps(dict(**state, sim_state=raw.tolist()))+"\n")
            if step % H == 0:
                states.flush()
                stream.flush()
                frame = camera.frame(raw)
                frame.save(root / "frames" / f"{step:04d}.png", compress_level=1)
                frames.append(frame.resize((480, 480)).quantize(colors=128))
                if step == H or (step and step % 25 == 0):
                    frames[0].save(root / "preview.gif", save_all=True, append_images=frames[1:],
                                   duration=250, loop=0, optimize=False)
                    (root / "preview.gif").replace(root / "rollout.gif")
                print(json.dumps(state), flush=True)
                if step < STEPS:
                    actions = read_decision(env, step, log)
                    if actions is None:
                        break
    result = metrics.summary(rows)
    (root / "result.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    env = create()
    try:
        camera = Camera(env.sim.model._model)
        try:
            trial(env, args.output, camera)
        finally:
            camera.close()
    finally:
        env.close()
