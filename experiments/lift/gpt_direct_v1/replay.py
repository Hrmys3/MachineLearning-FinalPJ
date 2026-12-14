"""Validate the recorded v1 episode in a fresh simulator and render both cameras."""
import argparse
import csv
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mlpj.lift.eval.gpt_lift_score import score_episode
from mlpj.lift.eval.gpt_lift_session import CAMERAS, rgb, simulator
from mlpj.lift.object_variants import clearance


def frame(obs, step, bottom, streak, grip, fonts, label):
    canvas = Image.new("RGB", (1088, 720), "#101d30")
    draw = ImageDraw.Draw(canvas)
    regular, bold = fonts
    draw.text((24, 14), f"GPT-Direct   /   Panda Lift     •     {label}", font=bold, fill="white")
    draw.text((1064, 16), f"Step {step:03d} / 100    {step/20:.2f} s", font=regular,
              anchor="ra", fill="#9adfd5")
    for i, name in enumerate(("External camera", "Wrist camera")):
        x = 24 + 528*i
        draw.text((x, 60), name, font=regular, fill="#b3c7df")
        canvas.paste(rgb(obs, CAMERAS[i]).resize((512, 512), Image.Resampling.BILINEAR), (x, 96))
    draw.text((24, 624), f"Gripper: {grip}", font=regular, fill="white")
    draw.text((295, 624), f"Bottom clearance: {bottom*1000:.1f} mm", font=regular, fill="white")
    draw.text((1064, 624), f"Lift streak: {streak/20:.2f} s", anchor="ra",
              font=regular, fill="#9adfd5")
    draw.rectangle((24, 672, 1064, 681), fill="#2c4462")
    if streak:
        draw.rectangle((24, 672, 24+1040*min(1,streak/40), 681), fill="#54d9bb")
    draw.text((24, 688), "2 s hold     /     continuous native height criterion", font=regular, fill="#b3c7df")
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--video", type=Path, required=True)
    args = parser.parse_args()
    root = args.episode
    score_episode(root)
    config = json.loads((root / "config.json").read_text())
    name = Path(config["random_set"]["path"]).stem.replace("_", " ").capitalize()
    label = f"{name} {config['episode_id']:02d}"
    with (root / "steps.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    physical = [json.loads(line) for line in (root / "physical_states.jsonl").read_text().splitlines()]
    decisions = [json.loads(line) for line in (root / "decisions.jsonl").read_text().splitlines()]
    actions = [a for block in decisions for a in block["actions"]]
    fonts = [ImageFont.truetype(name, size) for name, size in
             [("DejaVuSans.ttf", 21), ("DejaVuSans-Bold.ttf", 27)]]
    streak = 0
    frames = []
    with simulator(config, config["episode_id"], True) as (env, obs, spec):
        frames.append(frame(obs, 0, clearance(env, spec), 0, "initial", fonts, label))
        for i, (action, row, sample) in enumerate(zip(actions, rows, physical, strict=True), 1):
            np.testing.assert_array_equal(sample["action"], action)
            obs, *_ = env.step(np.array(action))
            for key, field in (("robot0_eef_pos", "eef_position"), ("robot0_eef_quat", "eef_quaternion_xyzw"),
                               ("robot0_gripper_qpos", "gripper_qpos"), ("cube_pos", "cube_position"),
                               ("cube_quat", "cube_quaternion_xyzw")):
                np.testing.assert_allclose(obs[key], sample["after"][field], atol=1e-10, rtol=0)
            bottom = clearance(env, spec)
            np.testing.assert_allclose(bottom, float(row["object_bottom_clearance"]), atol=1e-10, rtol=0)
            success = bool(env._check_success())
            if success != bool(int(row["native_success"])) or (bottom > 0.02) != bool(int(row["geometric_success"])):
                raise ValueError(f"step {i} success mismatch")
            streak = streak + 1 if success else 0
            grip = "close" if action[6] > 0 else "open" if action[6] < 0 else "neutral"
            frames.append(frame(obs, i, bottom, streak, grip, fonts, label))
    print("Verified 100 steps against recorded states and height criteria", flush=True)
    subprocess.run(["ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", "1088x720", "-r", "20", "-i", "-", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.video)],
                   input=b"".join(f.tobytes() for f in frames), check=True)


if __name__ == "__main__":
    main()
