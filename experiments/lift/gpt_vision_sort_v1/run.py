"""One randomized trial. Only RGB and proprioception are passed to the online controller."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import mujoco as mj
import numpy as np
import robosuite
from PIL import Image

from controller import Policy
from scene import STEPS, controller_spec, create
from score import Metrics


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(obs, env, step):
    robot = dict(pos=obs["robot0_eef_pos"].tolist(), quat=obs["robot0_eef_quat"].tolist(),
                 fingers=obs["robot0_gripper_qpos"].tolist())
    return dict(step=step, robot=robot, sim_state=env.sim.get_state().flatten().tolist())


def freeze(root, env, seed, mode, shift):
    source = root / "source"
    source.mkdir()
    for name in ("scene.py", "run.py", "score.py", "controller.py"):
        shutil.copyfile(Path(__file__).with_name(name), source / name)
    np.save(root / "initial.npy", env.sim.get_state().flatten())
    mj.mj_saveModel(env.sim.model._model, str(root / "model.mjb"))
    (root / "model.xml").write_text(env.sim.model.get_xml())
    config = dict(task="VisualSort", seed=seed, steps=STEPS, hz=20, vision_hz=10, policy=mode,
                  camera_offset_m=.05 if shift else 0., offset_steps=60 if shift else 0,
                  layout=env.params, controller=controller_spec(), robosuite=robosuite.__version__,
                  mujoco=mj.__version__, commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  hashes={str(p.relative_to(root)): digest(p) for p in root.rglob("*") if p.is_file()})
    (root / "config.json").write_text(json.dumps(config, indent=2))


def run(root, seed, mode, shift=False):
    root.mkdir(parents=True, exist_ok=False)
    (root / "frames").mkdir()
    env = create(seed)
    try:
        obs = env.reset()
        freeze(root, env, seed, mode, shift)
        metrics = Metrics(env)
        policy = Policy(mode)
        opt = mj.MjvOption()
        opt.geomgroup[0] = 0
        opt.sitegroup[:] = 0
        rows = []
        with (root / "steps.csv").open("x", newline="") as log, \
                (root / "states.jsonl").open("x") as states, \
                (root / "frames.sha256").open("x") as hashes, \
                (root / "decisions.jsonl").open("x") as commands, \
                mj.Renderer(env.sim.model._model, 320, 320) as renderer:
            for step in range(STEPS+1):
                row = metrics.measure(step)
                if not step:
                    writer = csv.DictWriter(log, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                rows.append(row)
                state = snapshot(obs, env, step)
                states.write(json.dumps(state, allow_nan=False)+"\n")
                rgb = None
                if step%2 == 0:
                    renderer.update_scene(env.sim.data._data, camera="overhead", scene_option=opt)
                    if shift and step < 60:
                        # Stress test only. Displace both camera eyes, never a physical body.
                        for eye in renderer.scene.camera:
                            eye.pos[0] += .05
                    rgb = renderer.render().copy()
                    path = root / "frames" / f"{step:04d}.png"
                    Image.fromarray(rgb).save(path, compress_level=1)
                    hashes.write(f"{digest(path)}  {path.relative_to(root)}\n")
                if step == STEPS:
                    break
                decision = policy.act(step, state["robot"], rgb)
                commands.write(json.dumps(decision, allow_nan=False)+"\n")
                if step%10 == 0 or decision["reason"]:
                    for stream in (log, states, hashes, commands):
                        stream.flush()
                    print(step, decision["phase"], decision["target"], decision["reason"],
                          np.round(state["robot"]["pos"], 3), flush=True)
                action = np.asarray(decision["action"])
                if action.shape != (7,) or not np.isfinite(action).all() or np.max(np.abs(action)) > 1:
                    raise ValueError("Invalid action")
                obs, _, done, _ = env.step(action)
                if done:
                    raise RuntimeError(f"Premature termination after step {step}")
        result = metrics.summary(rows)
        (root / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        print(result)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy", choices=["tracking", "blind", "recover"], default="tracking")
    parser.add_argument("--shift", action="store_true", help="Offset the camera by +50 mm for the first 3 s")
    args = parser.parse_args()
    run(args.output, args.seed, args.policy, args.shift)
