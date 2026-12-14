"""Interactive SquareNut assembly. Only cameras and proprioception go to stdout."""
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

STEPS = 200
H = 5
SEED = 20261213


def create(cameras):
    np.random.seed(SEED)
    random.seed(SEED)
    with h5py.File("data/lift/object_dev100_v1/box.hdf5") as original:
        controller = json.loads(original.attrs["env_args"])["env_kwargs"]["controller_configs"]
    return suite.make("NutAssemblySquare", robots="Panda", controller_configs=controller,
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
    nut = env.obj_body_id["SquareNut"]
    pos = data.body_xpos[nut].copy()
    rot = data.body_xmat[nut].reshape(3, 3)
    peg = env.peg1_body_id
    peg_geom = model.body_geomadr[peg]
    center = data.geom_xpos[peg_geom]
    axes = data.geom_xmat[peg_geom].reshape(3, 3)
    sx, sy, sz = model.geom_size[peg_geom]
    # Test the four peg edges against both faces of the square opening.
    offsets = np.array([[x, y, 0] for x in (-sx, sx) for y in (-sy, sy)])
    mid = (offsets @ axes.T + center - pos) @ rot
    axis = rot.T @ axes[:, 2]
    threaded = False
    if abs(axis[2]) > 1e-8:
        t = (np.array([-.01, .01])[:, None] - mid[:, 2]) / axis[2]
        corners = mid + t[:, :, None]*axis
        threaded = np.max(np.abs(t)) <= sz and np.max(np.abs(corners[:, :, :2])) <= .02275
    nut_geoms = set(env.obj_geom_id["SquareNut"])
    other = set()
    for contact in data.contact[:data.ncon]:
        if contact.geom1 in nut_geoms:
            other.add(contact.geom2)
        if contact.geom2 in nut_geoms:
            other.add(contact.geom1)
    table = model.geom_name2id("table_collision") in other
    touches = any((model.geom_id2name(int(g)) or "").startswith(("gripper", "robot")) for g in other)
    native = bool(env._check_success())
    return dict(step=step, native_success=int(native), gripper_command=grip,
                xy_error_mm=float(1000*np.linalg.norm(pos[:2]-center[:2])),
                nut_height_mm=float(1000*(pos[2]-env.table_offset[2])),
                threaded=int(threaded), robot_contact=int(touches), on_table=int(table),
                released_assembly=int(native and threaded and table and not touches))


def run(env, root):
    obs = env.reset()
    (root / "frames").mkdir()
    np.save(root / "initial.npy", env.sim.get_state().flatten())
    (root / "model.xml").write_text(env.sim.model.get_xml())
    config = dict(task="NutAssemblySquare", seed=SEED, steps=STEPS, H=H, hz=20,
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
                if step:
                    save_rollout_gif(frames, list(range(step+1)), root / "tmp.gif")
                    (root / "tmp.gif").replace(root / "rollout.gif")
                print(json.dumps(state), flush=True)
                if step < STEPS:
                    actions = read_decision(env, step, H, log)
    result = {}
    for key in ("native_success", "threaded", "released_assembly"):
        streak = best = 0
        for r in rows[1:]:
            streak = streak+1 if r[key] else 0
            best = max(streak, best)
        result[key] = dict(first=next((r["step"] for r in rows[1:] if r[key]), None),
                           final=bool(streak), longest=best, terminal_steps=streak)
    result["strict_final_10"] = result["released_assembly"]["terminal_steps"] >= 10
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
