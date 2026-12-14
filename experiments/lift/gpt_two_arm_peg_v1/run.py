"""Interactive two-Panda assembly. Only RGB and robot proprioception inform decisions."""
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

STEPS, H, SEED = 160, 5, 20261213
TASK = "TwoArmPegInHole"
# Fixed camera positions and targets, in world coordinates.
VIEWS = {
    "frontview": ([2.05, 0, 1.56], [0, 0, .96]),
    "agentview": ([.55, .55, 1.40], [0, 0, 1.00]),
}


def create(cameras):
    np.random.seed(SEED)
    random.seed(SEED)
    with h5py.File("data/lift/object_dev100_v1/box.hdf5") as source:
        controller = json.loads(source.attrs["env_args"])["env_kwargs"]["controller_configs"]
    env = suite.make(TASK, robots=["Panda", "Panda"], env_configuration="opposed",
                     gripper_types=None, controller_configs=controller, use_object_obs=False,
                     has_renderer=False, has_offscreen_renderer=cameras, use_camera_obs=cameras,
                     camera_names=list(VIEWS), camera_heights=384, camera_widths=384,
                     control_freq=20, lite_physics=False, hard_reset=False, horizon=STEPS+5)
    if env.action_dim != 12:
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
    if actions.shape != (H, 12) or actions.dtype.kind not in "iuf":
        raise ValueError("Expected five rows with six commands per robot")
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


def geometry(p, v, radius, half_length):
    """Cylinder in the true aperture frame. All inputs and output distances in metres."""
    cosine = np.clip(abs(v[2]), 0., 1.)
    radial = np.linalg.norm(np.cross(p, v))
    angle = np.degrees(np.arccos(cosine))
    if cosine < 1e-8:
        return radial, angle, None, None, False
    # Cross-section of an oblique cylinder is an ellipse. Check both faces of the
    # 20 mm thick plate. Between the faces its center translates linearly.
    t = (np.array([-.010, .010]) - p[2]) / v[2]
    centers = p[:2] + t[:, None]*v[:2]
    extents = radius * np.sqrt(1 + np.square(v[:2] / v[2]))
    clearance = .050 - np.max(np.abs(centers) + extents)
    cap_allowance = radius * np.linalg.norm(v[:2]) / cosine
    protrusion = half_length - max(t) - cap_allowance
    root_margin = half_length + min(t) - cap_allowance
    through = min(protrusion, root_margin, clearance) > 0
    return radial, angle, clearance, protrusion, through


def peg_size(env):
    idx = env.sim.model.geom_name2id(env.peg.contact_geoms[0])
    return env.sim.model.geom_size[idx, :2]


def measure(env, step):
    model, data = env.sim.model, env.sim.data
    peg, plate = env.peg_body_id, env.hole_body_id
    rot = data.body_xmat[plate].reshape(3, 3)
    # The four boxes in plate-with-hole.xml are centered around x=110 mm.
    # Keep the benchmark's separate x=100 mm reference for native scoring.
    p = rot.T @ (data.body_xpos[peg] - data.body_xpos[plate]) - [.11, 0, 0]
    v = rot.T @ data.body_xmat[peg].reshape(3, 3)[:, 2]
    error, angle, clearance, protrusion, through = geometry(p, v, *peg_size(env))
    t, d, cos = env._compute_orientation()
    native = bool(env._check_success())
    peg_geoms = {model.geom_name2id(g) for g in env.peg.contact_geoms}
    plate_geoms = {model.geom_name2id(g) for g in env.hole.contact_geoms}
    contacts = [c.dist for c in data.contact[:data.ncon]
                if (c.geom1 in peg_geoms and c.geom2 in plate_geoms)
                or (c.geom2 in peg_geoms and c.geom1 in plate_geoms)]
    return dict(step=step, native_success=int(native), through=int(through),
                axis_error_mm=1000*error, angle_deg=angle,
                clearance_mm=None if clearance is None else 1000*clearance,
                protrusion_mm=None if protrusion is None else 1000*protrusion,
                peg_plate_contact=int(bool(contacts)), contact_dist_mm=1000*min(contacts) if contacts else None,
                native_t_mm=1000*t, native_d_mm=1000*d, native_cos=cos,
                strict_success=int(native and through and not contacts))


def summarize(rows):
    result = {}
    for key in ("native_success", "through", "strict_success"):
        streak = best = 0
        for r in rows[1:]:
            streak = streak+1 if r[key] else 0
            best = max(streak, best)
        result[key] = dict(first=next((r["step"] for r in rows[1:] if r[key]), None),
                           final=bool(streak), longest=best, terminal_steps=streak)
    result["strict_final_40"] = result["strict_success"]["terminal_steps"] >= 40
    result["peg_plate_contact_steps"] = sum(r["peg_plate_contact"] for r in rows[1:])
    return result


def run(env, root):
    obs = env.reset()
    (root / "frames").mkdir()
    np.save(root / "initial.npy", env.sim.get_state().flatten())
    (root / "model.xml").write_text(env.sim.model.get_xml())
    radius, half_length = peg_size(env)
    config = dict(task=TASK, robots=["Panda", "Panda"], layout="opposed",
                  seed=SEED, steps=STEPS, H=H, hz=20, cameras=VIEWS,
                  radius_mm=1000*radius, length_mm=2000*half_length,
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
                                              quat=obs[f"robot{i}_eef_quat"].tolist()) for i in range(2)])
            states.write(json.dumps(dict(**state, sim_state=env.sim.get_state().flatten().tolist()))+"\n")
            states.flush()
            pair = Image.new("RGB", (768, 384))
            for i, name in enumerate(VIEWS):
                pair.paste(rgb(obs, name), (i*384, 0))
            pair.save(root / "frames" / f"{step:04d}.png", compress_level=1)
            frames.append(pair.resize((512, 256)).quantize(colors=96))
            if step % H == 0:
                if step == H or (step and step % 20 == 0):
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
