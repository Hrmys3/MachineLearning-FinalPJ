"""Interactive two-Panda transport. Only RGB and robot proprioception inform decisions."""
import argparse
import csv
import hashlib
import json
import random
import subprocess
import time
from pathlib import Path

import h5py
import mujoco
import numpy as np
import robosuite as suite
from PIL import Image
from scipy.spatial.transform import Rotation

from mlpj.lift.eval.gpt_lift_session import rgb
from mlpj.lift.eval.rollout_video import save_rollout_gif

STEPS, H, SEED = 400, 5, 20261213
TASK = "TwoArmTransport"
# Fixed camera positions and targets, in world coordinates.
VIEWS = {
    "frontview": ([2.32, 0, 1.90], [0, 0, .94]),
    "birdview": ([.03, 0, 2.72], [0, 0, .84]),
}


CAMERAS = [*VIEWS, "robot0_eye_in_hand", "robot1_eye_in_hand"]


def create(cameras):
    np.random.seed(SEED)
    random.seed(SEED)
    with h5py.File("data/lift/object_dev100_v1/box.hdf5") as source:
        controller = json.loads(source.attrs["env_args"])["env_kwargs"]["controller_configs"]
    env = suite.make(TASK, robots=["Panda", "Panda"], env_configuration="opposed",
                     controller_configs=controller, use_object_obs=False,
                     has_renderer=False, has_offscreen_renderer=cameras, use_camera_obs=cameras,
                     camera_names=CAMERAS, camera_heights=320, camera_widths=320,
                     control_freq=20, lite_physics=False, hard_reset=False, horizon=STEPS+5)
    if env.action_dim != 14:
        raise ValueError(f"Unexpected action dimension {env.action_dim}")
    for name, (origin, target) in VIEWS.items():
        idx = env.sim.model.camera_name2id(name)
        back = np.subtract(origin, target)
        back /= np.linalg.norm(back)
        right = np.cross([0, 0, 1], back)
        right /= np.linalg.norm(right)
        axes = np.column_stack((right, np.cross(back, right), back))
        env.sim.model.cam_pos[idx] = origin
        env.sim.model.cam_quat[idx] = np.roll(Rotation.from_matrix(axes).as_quat(), 1)
    return env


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
            intent, actions = parse_block(input(), step)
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


def measure(env, step):
    group, sim = env.transport, env.sim
    payload = set(group.payload_geom_ids)
    trash = set(group.trash_geom_ids)
    lid = {sim.model.geom_name2id(g) for g in group.lid.contact_geoms}
    fingers = []
    for robot in env.robots:
        parts = robot.gripper["right"].important_geoms
        fingers.append([{sim.model.geom_name2id(g) for g in parts[k]}
                        for k in ("left_finger", "right_finger")])
    touches = [set(), set()]
    robot_contact = False
    for c in sim.data.contact[:sim.data.ncon]:
        for obj, other in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
            if obj not in payload | trash | lid:
                continue
            if obj in payload:
                touches[0].add(other)
            if obj in trash:
                touches[1].add(other)
            name = sim.model.geom_id2name(other) or sim.model.body_id2name(sim.model.geom_bodyid[other]) or ""
            if name.startswith(("gripper", "robot")):
                robot_contact = True
    a, b = [all(bool(side & touches[0]) for side in parts) for parts in fingers]
    native = bool(env._check_success())
    return dict(step=step, trash_in_bin=int(group.trash_in_trash_bin),
                payload_in_bin=int(group.payload_in_target_bin), native_success=int(native),
                released_success=int(native and not robot_contact),
                a_grasp=int(a), b_grasp=int(b), both_grasp=int(a and b),
                b_grasp_trash=int(all(bool(side & touches[1]) for side in fingers[1])),
                robot_contact=int(robot_contact),
                **{f"{label}_{axis}_mm": float(1000*value)
                   for label, pos in (("lid", group.lid_handle_pos), ("payload", group.payload_pos),
                                      ("trash", group.trash_pos), ("target", group.target_bin_pos),
                                      ("waste", group.trash_bin_pos))
                   for axis, value in zip("xyz", pos)})


def summarize(rows):
    result = {}
    for key in ("trash_in_bin", "payload_in_bin", "native_success", "released_success", "a_grasp", "b_grasp", "both_grasp"):
        streak = best = 0
        for r in rows[1:]:
            streak = streak+1 if r[key] else 0
            best = max(streak, best)
        result[key] = dict(first=next((r["step"] for r in rows[1:] if r[key]), None),
                           final=bool(streak), longest=best, terminal_steps=streak)
    result["strict_final_40"] = result["released_success"]["terminal_steps"] >= 40
    return result


def run(env, root):
    obs = env.reset()
    (root / "frames").mkdir()
    np.save(root / "initial.npy", env.sim.get_state().flatten())
    (root / "model.xml").write_text(env.sim.model.get_xml())
    config = dict(task=TASK, robots=["Panda", "Panda"], layout="opposed",
                  seed=SEED, steps=STEPS, H=H, hz=20, cameras=VIEWS,
                  views=CAMERAS, resolution=320,
                  robosuite=suite.__version__, mujoco=mujoco.__version__,
                  code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (root / "config.json").write_text(json.dumps(config, indent=2))
    frames, rows = [], []
    with (root / "steps.csv").open("x", newline="") as stream, (root / "decisions.jsonl").open("x") as log, \
            (root / "states.jsonl").open("x") as states:
        for step in range(STEPS+1):
            if step:
                obs, _, done, _ = env.step(actions[(step-1) % H])
                if done:
                    raise RuntimeError("Premature stop")
            row = measure(env, step)
            if step == 0:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            rows.append(row)
            writer.writerow(row)
            stream.flush()
            state = dict(step=step, arms=[dict(pos=obs[f"robot{i}_eef_pos"].tolist(),
                                              quat=obs[f"robot{i}_eef_quat"].tolist(),
                                              fingers=obs[f"robot{i}_gripper_qpos"].tolist()) for i in range(2)])
            states.write(json.dumps(dict(**state, sim_state=env.sim.get_state().flatten().tolist()))+"\n")
            states.flush()
            pair = Image.new("RGB", (640, 640))
            for i, name in enumerate(CAMERAS):
                pair.paste(rgb(obs, name), (i%2*320, i//2*320))
            pair.save(root / "frames" / f"{step:04d}.png", compress_level=1)
            frames.append(pair.resize((448, 448)).quantize(colors=96))
            if step % H == 0:
                if step == H or (step and step % 40 == 0):
                    save_rollout_gif(frames, list(range(step+1)), root / "tmp.gif")
                    (root / "tmp.gif").replace(root / "rollout.gif")
                print(json.dumps(state), flush=True)
                if step < STEPS:
                    actions = read_decision(env, step, log)
    result = summarize(rows)
    (root / "result.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    env = create(True)
    try:
        run(env, args.output)
    finally:
        env.close()
