"""Interactive ToolHang challenge. Only cameras and proprioception go to stdout."""
import argparse
import csv
import hashlib
import json
import random
import subprocess
from pathlib import Path

import h5py
import mujoco
import numpy as np
import robosuite as suite
from PIL import Image
from scipy.spatial.transform import Rotation

from mlpj.lift.eval.gpt_lift_session import CAMERAS, read_decision, rgb, robot_state
from mlpj.lift.eval.rollout_video import save_rollout_gif

STEPS = 500
H = 5
SEED = 20261213


def create(cameras):
    np.random.seed(SEED)
    random.seed(SEED)
    with h5py.File("data/lift/object_dev100_v1/box.hdf5") as original:
        controller = json.loads(original.attrs["env_args"])["env_kwargs"]["controller_configs"]
    return suite.make("ToolHang", robots="Panda", controller_configs=controller,
                      has_renderer=False, has_offscreen_renderer=cameras, use_camera_obs=cameras,
                      camera_names=list(CAMERAS), camera_heights=384, camera_widths=384,
                      control_freq=20, lite_physics=False, hard_reset=False, horizon=STEPS+5)


def calibration(env, obs):
    """Intrinsic and extrinsic calibration, in world and wrist frames respectively."""
    result = {}
    for index, name in enumerate(CAMERAS):
        cam = env.sim.model.camera_name2id(name)
        origin = env.sim.data.cam_xpos[cam].copy()
        axes = env.sim.data.cam_xmat[cam].reshape(3, 3).copy()
        if index:
            inv = Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix().T
            origin = inv @ (origin - obs["robot0_eef_pos"])
            axes = inv @ axes
        result[name] = dict(origin=origin.tolist(), axes=axes.tolist(),
                            focal_px=float(192 / np.tan(np.deg2rad(env.sim.model.cam_fovy[cam]/2))))
    return result


def measure(env, step, grip):
    model, data = env.sim.model, env.sim.data
    def site(name):
        return data.site_xpos[env.obj_site_id[name]]

    def name_of(idx):
        return model.geom_id2name(int(idx)) or model.body_id2name(model.geom_bodyid[idx]) or ""

    touched = set()
    for contact in data.contact[:data.ncon]:
        a, b = name_of(contact.geom1), name_of(contact.geom2)
        for first, second in ((a, b), (b, a)):
            if first.startswith(("gripper", "robot")):
                touched.add(second.split("_")[0])
    frame = bool(env._check_frame_assembled())
    tool = bool(env._check_tool_on_frame())
    native = bool(env._check_success())
    released = native and not touched.intersection({"stand", "frame", "tool"})
    rim = np.mean([data.geom_xpos[env.obj_geom_id[f"stand_wall_{i}"]]
                   for i in range(4)], axis=0)
    rim += data.body_xmat[env.obj_body_id["stand"]].reshape(3, 3)[:, 2] * .075
    delta = site("frame_tip_site") - rim
    hook = site("frame_intersection_site") - site("frame_hang_site")
    hole = site("tool_hole1_center") - site("frame_hang_site")
    error = np.linalg.norm(np.cross(hole, hook)) / np.linalg.norm(hook)
    insertion = np.dot(hole, hook) / np.linalg.norm(hook)
    ring = [env.obj_geom_id[f"tool_hole1_hc_{i}"] for i in range(env.tool_args["ngeoms"])]
    contacts = set()
    for contact in data.contact[:data.ncon]:
        if contact.geom1 in ring:
            contacts.add(name_of(contact.geom2))
        if contact.geom2 in ring:
            contacts.add(name_of(contact.geom1))
    return dict(step=step, native_success=int(native), gripper_command=grip,
                frame_assembled=int(frame), tool_hung=int(tool), released_success=int(released),
                frame_contact=int("frame" in touched), tool_contact=int("tool" in touched),
                stand_contact=int("stand" in touched),
                tip_dx_mm=float(1000*delta[0]), tip_dy_mm=float(1000*delta[1]),
                tip_dz_mm=float(1000*delta[2]), hole_axis_error_mm=float(1000*error),
                insertion_mm=float(1000*insertion),
                ring_on_bar=int("frame_horizontal_frame" in contacts),
                ring_on_end=int("frame_hook_frame" in contacts),
                frame_grip_z_mm=float(1000*(data.geom_xpos[model.geom_name2id("frame_grip_frame"), 2]-.8)),
                wrench_z_mm=float(1000*(data.body_xpos[env.obj_body_id["tool"], 2]-.8)))


def run(env, root):
    obs = env.reset()
    (root / "frames").mkdir()
    np.save(root / "initial.npy", env.sim.get_state().flatten())
    (root / "model.xml").write_text(env.sim.model.get_xml())
    config = dict(task="ToolHang", seed=SEED, steps=STEPS, H=H, hz=20,
                  calibration=calibration(env, obs), robosuite=suite.__version__, mujoco=mujoco.__version__,
                  code_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (root / "config.json").write_text(json.dumps(config, indent=2))
    frames, rows = [], []
    with (root / "steps.csv").open("x", newline="") as stream, (root / "decisions.jsonl").open("x") as log, \
            (root / "states.jsonl").open("x") as states:
        for step in range(STEPS+1):
            if step:
                action = actions[(step-1) % H]
                obs, _, done, _ = env.step(action)
                if done:
                    raise RuntimeError("premature stop")
            row = measure(env, step, float(action[6]) if step else 0.)
            if step == 0:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            rows.append(row)
            writer.writerow(row)
            stream.flush()
            state = dict(step=step, **robot_state(obs))
            states.write(json.dumps(dict(**state, sim_state=env.sim.get_state().flatten().tolist()))+"\n")
            states.flush()
            pair = Image.new("RGB", (768,384))
            for i, name in enumerate(CAMERAS):
                pair.paste(rgb(obs, name), (i*384, 0))
            pair.save(root / "frames" / f"{step:04d}.png", compress_level=1)
            frames.append(pair.resize((512,256)).quantize(colors=96))
            if step % H == 0:
                if step == H or (step and step % 25 == 0):
                    save_rollout_gif(frames, list(range(step+1)), root / "tmp.gif")
                    (root / "tmp.gif").replace(root / "rollout.gif")
                print(json.dumps(state), flush=True)
                if step < STEPS:
                    actions = read_decision(env, step, H, log)
    result = {}
    for key in ("frame_assembled", "tool_hung", "native_success", "released_success"):
        streak = best = 0
        for r in rows[1:]:
            streak = streak+1 if r[key] else 0
            best = max(streak, best)
        result[key] = dict(first=next((r["step"] for r in rows[1:] if r[key]), None),
                           final=bool(streak), longest=best, terminal_steps=streak)
    result["strict_final_40"] = result["released_success"]["terminal_steps"] >= 40
    (root / "result.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    env = create(True)
    try:
        run(env, args.output)
    finally:
        env.close()
