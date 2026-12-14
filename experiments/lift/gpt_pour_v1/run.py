"""Level 7 interactive trial. Emit robot proprioception and views only until done."""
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

from scene import BIN_X, CROSS, H, HALF_X, HALF_Y, SEED, SPEED, STEPS, VIEWS, controller_spec, create
from score import Metrics


class Camera:
    def __init__(self, model):
        self.model = model
        self.data = mujoco.MjData(model)
        self.options = mujoco.MjvOption()
        self.options.geomgroup[0] = 0
        self.options.sitegroup[:] = 0
        self.renderer = mujoco.Renderer(model, 320, 320)

    def frame(self, state):
        m, d = self.model, self.data
        d.time = state[0]
        d.qpos[:] = state[1:m.nq + 1]
        d.qvel[:] = state[m.nq + 1:]
        mujoco.mj_forward(m, d)
        frame = Image.new("RGB", (640, 640))
        for i, camera in enumerate(VIEWS):
            self.renderer.update_scene(d, camera=camera, scene_option=self.options)
            frame.paste(Image.fromarray(self.renderer.render()), (i % 2 * 320, i // 2 * 320))
        return frame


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


def freeze(env, root, prefix_path, prefix_steps):
    (root / "frames").mkdir()
    (root / "source").mkdir()
    hashes = {}
    for name in ("run.py", "score.py", "scene.py"):
        source = Path(__file__).with_name(name)
        shutil.copyfile(source, root / "source" / name)
        hashes[name] = hashlib.sha256(source.read_bytes()).hexdigest()
    config = dict(task="MovingPour", seed=SEED, hz=20, H=H, steps=STEPS, controller=controller_spec(),
                  bin_x=BIN_X, bin_half_extents=[HALF_X, HALF_Y], speed=SPEED, crossing=CROSS,
                  cameras=VIEWS, robosuite=robosuite.__version__, mujoco=mujoco.__version__,
                  sources=hashes, prefix_steps=prefix_steps, prefix_path=str(prefix_path),
                  prefix_hash=hashlib.sha256(prefix_path.read_bytes()).hexdigest() if prefix_path else None,
                  commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    (root / "config.json").write_text(json.dumps(config, indent=2))
    np.save(root / "initial.npy", env.sim.get_state().flatten())
    (root / "model.xml").write_text(env.sim.model.get_xml())
    mujoco.mj_saveModel(env.sim.model._model, str(root / "model.mjb"))


def trial(env, root, camera, prefix_path, prefix_steps):
    prefix = prefix_path.read_text().splitlines() if prefix_path else []
    if prefix_steps % H != 0 or not 0 <= prefix_steps <= min(len(prefix)*H, STEPS):
        raise ValueError("Prefix must be a whole number of available blocks")
    obs = env.reset()
    freeze(env, root, prefix_path, prefix_steps)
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
                frames.append(frame.resize((448, 448)).quantize(colors=128))
                if (step and step % 25 == 0) or step == H:
                    frames[0].save(root / "preview.gif", save_all=True, append_images=frames[1:],
                                   duration=250, loop=0, optimize=False)
                    (root / "preview.gif").replace(root / "rollout.gif")
                if step < prefix_steps:
                    intent, actions = parse_block(prefix[step//H], step)
                    log.write(json.dumps(dict(step_before=step, intent=intent, actions=actions.tolist(),
                                              replayed=True, wait_seconds=0, invalid_attempts=0),
                                         ensure_ascii=False)+"\n")
                    log.flush()
                    continue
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
    parser.add_argument("--prefix", type=Path)
    parser.add_argument("--prefix-steps", type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    env = create()
    try:
        camera = Camera(env.sim.model._model)
        try:
            trial(env, args.output, camera, args.prefix, args.prefix_steps)
        finally:
            camera.renderer.close()
    finally:
        env.close()
