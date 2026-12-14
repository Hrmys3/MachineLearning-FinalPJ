"""A persistent, paused-between-blocks Lift simulator for interactive decisions."""
import argparse
import csv
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

import h5py
import numpy as np
from PIL import Image
import yaml

from mlpj.common.paths import PROJECT_ROOT
from mlpj.lift.eval.gpt_action_interface import parse_block
from mlpj.lift.eval.lift_protocol import evaluation_ids
from mlpj.lift.eval.phase_diagnostics import PhaseDiagnostics
from mlpj.lift.eval.rollout_video import save_rollout_gif
from mlpj.lift.object_variants import clearance, verify_variant

CAMERAS = ("agentview", "robot0_eye_in_hand")


@contextmanager
def simulator(settings, episode, cameras):
    import robosuite as suite

    selection = SimpleNamespace(initial_states="random", settings={**settings, "eval": {}})
    if episode not in evaluation_ids(selection):
        raise ValueError("unknown initial state")
    with h5py.File(settings["random_set"]["path"]) as source:
        meta = json.loads(source.attrs["env_args"])
        spec = json.loads(source.attrs["object_variant"])
        xml = source.attrs["model_xml"]
        if isinstance(xml, bytes):
            xml = xml.decode()
        state = source["states"][episode]
    kwargs = meta["env_kwargs"].copy()
    kwargs.update(has_renderer=False, has_offscreen_renderer=cameras, use_camera_obs=cameras,
                  camera_names=list(CAMERAS), camera_heights=256, camera_widths=256,
                  lite_physics=False, horizon=250, control_freq=settings["control_freq"])
    env = suite.make(meta["env_name"], **kwargs)
    try:
        env.reset()
        env.reset_from_xml_string(env.edit_model_xml(xml))
        env.sim.reset()
        env.sim.set_state_from_flattened(state)
        env.sim.forward()
        env.robots[0].reset(deterministic=True)
        env.sim.set_state_from_flattened(state)
        env.sim.forward()
        env._update_observables(force=True)
        obs = env._get_observations()
        np.testing.assert_allclose(env.sim.get_state().flatten(), state, atol=1e-10, rtol=0)
        verify_variant(env, spec)
        yield env, obs, spec
    finally:
        env.close()


def robot_state(obs):
    return {key: obs["robot0_" + key].tolist() for key in ("eef_pos", "eef_quat", "gripper_qpos")}


def rgb(obs, camera):
    return Image.fromarray(np.flipud(obs[camera + "_image"]).copy())


def show_observation(obs, directory, step):
    # Average 2x2 RGB pixels, matching the ACT 256 -> 128 bilinear sample centers.
    directory.mkdir()
    pair = Image.new("RGB", (256, 128))
    for i, camera in enumerate(CAMERAS):
        image = rgb(obs, camera).resize((128, 128), Image.Resampling.BOX)
        image.save(directory / f"{camera}.png")
        pair.paste(image, (i * 128, 0))
    pair.resize((768, 384), Image.Resampling.NEAREST).save(directory / "pair.png")
    message = json.dumps(dict(step=step, **robot_state(obs)))
    (directory / "robot_state.json").write_text(message + "\n")
    print(message, flush=True)


def check_controls(env, obs):
    start = env.sim.data.time
    for axis in range(3):
        previous = obs["robot0_eef_pos"].copy()
        action = np.zeros(7)
        action[axis], action[6] = 0.08, -1
        for _ in range(5):
            obs, *_ = env.step(action)
        delta = obs["robot0_eef_pos"] - previous
        print("positive axis", axis, "motion mm", (delta * 1000).round(2))
        if delta[axis] <= 0:
            raise ValueError("unexpected response")
    gap = abs(np.diff(obs["robot0_gripper_qpos"])[0])
    for _ in range(12):
        obs, *_ = env.step(np.array([0., 0., 0., 0., 0., 0., 1.]))
    closed = abs(np.diff(obs["robot0_gripper_qpos"])[0])
    if closed >= gap or not np.isclose(env.sim.data.time - start, 27 / 20):
        raise ValueError("gripper or timing mismatch")
    print("open / closed mm", gap * 1000, closed * 1000)


def read_decision(env, step, horizon, log):
    paused = env.sim.get_state().flatten().copy()
    started = time.monotonic()
    rejected = 0
    while True:
        line = input()
        try:
            intent, actions = parse_block(line, step, horizon)
            break
        except ValueError as exc:
            rejected += 1
            print(f"Rejected: {exc}", flush=True)
    np.testing.assert_array_equal(env.sim.get_state().flatten(), paused)
    entry = dict(step_before=step, actions=actions.tolist(), intent=intent,
                 wait_seconds=time.monotonic() - started, invalid_attempts=rejected)
    log.write(json.dumps(entry, ensure_ascii=False) + "\n")
    log.flush()
    return actions


def interact(env, obs, spec, settings, output, diagnostic, decisions, csv_file, actions_file):
    frames = [rgb(obs, CAMERAS[0])]
    observations = output / "observations"
    observations.mkdir()
    writer = None
    step = 0
    horizon = settings["execution_horizon"]
    started = time.monotonic()
    start_time = env.sim.data.time
    show_observation(obs, observations / "000", step)
    while step < settings["steps"]:
        actions = read_decision(env, step, horizon, decisions)
        for action in actions:
            before = diagnostic.snapshot(obs)
            obs, _, done, _ = env.step(action)
            step += 1
            if done or not np.isclose(env.sim.data.time - start_time, step / 20):
                raise RuntimeError("unexpected simulator termination or clock drift")
            diagnostic.step(step, "gpt_direct", action, before, diagnostic.snapshot(obs))
            bottom = clearance(env, spec)
            row = dict(step=step, action_source="gpt_direct", time_s=step / 20,
                       elapsed_seconds=time.monotonic() - started,
                       native_success=int(env._check_success()),
                       cube_z_after=float(env.sim.data.body_xpos[env.cube_body_id][2]),
                       geometric_success=int(bottom > spec["geometric_clearance_m"]),
                       object_bottom_clearance=bottom)
            row.update({f"action_{i}": value for i, value in enumerate(action)})
            if writer is None:
                writer = csv.DictWriter(csv_file, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            csv_file.flush()
            actions_file.write(json.dumps(dict(step=step, action=action.tolist())) + "\n")
            actions_file.flush()
            frames.append(rgb(obs, CAMERAS[0]))
        temporary = output / "updating.gif"
        save_rollout_gif(frames, list(range(step + 1)), temporary)
        temporary.replace(output / "rollout.gif")
        show_observation(obs, observations / f"{step:03d}", step)


def main():
    os.chdir(PROJECT_ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/lift/gpt_direct.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text())
    if (settings["steps"], settings["execution_horizon"], settings["control_freq"]) != (100, 5, 20):
        parser.error("GPT-Direct v1 uses 100 steps, H=5, 20 Hz")
    episode = settings["episode_id"]
    output = args.output / f"episode_{episode:04d}"
    output.mkdir(parents=True, exist_ok=False)
    source = Path(settings["random_set"]["path"])
    config = dict(**settings, policy="gpt_direct", agent="GPT-6.3-Astra interactive session",
                  code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  random_set_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  cameras=CAMERAS, image_size=[128, 128], hold_rule=False,
                  source_snapshot={f.name: f.read_text() for f in Path(__file__).parent.glob("gpt_*.py")})
    (output / "config.json").write_text(json.dumps(config, indent=2))
    (output / "parameters.yaml").write_text(args.config.read_text())
    with simulator(settings, episode, True) as (env, obs, spec):
        diagnostic = PhaseDiagnostics(output, env)
        try:
            with (output / "decisions.jsonl").open("x") as decisions, (output / "steps.csv").open(
                "x", newline=""
            ) as csv_file, (output / "actions.jsonl").open("x") as actions_file:
                interact(env, obs, spec, settings, output, diagnostic, decisions, csv_file, actions_file)
        finally:
            diagnostic.close()
    from mlpj.lift.eval.gpt_lift_score import score_episode
    result, performance = score_episode(output)
    print(json.dumps([result, performance], indent=2))
