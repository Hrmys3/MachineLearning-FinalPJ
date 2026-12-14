"""Side-by-side diagnostic view reconstructed from the two logged trajectories."""
import argparse
import csv
import json
import math
import subprocess
from pathlib import Path

import mujoco as mj
from PIL import Image, ImageDraw, ImageFont


def samples(path):
    states = [json.loads(line)["sim_state"] for line in (path / "states.jsonl").read_text().splitlines()]
    with (path / "steps.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    intervals = json.loads((path / "substeps.json").read_text())
    wall = {t for pair, spans in intervals["inclusive_intervals"].items()
            if "transport_target_bin_wall" in pair and "gripper1" in pair
            for lo, hi in spans for t in range(lo, hi + 1)}
    per_step = round(.05 / intervals["timestep_s"])
    for step in range(270, 331):
        count = sum(t in wall for t in range((step - 1) * per_step + 1, step * per_step + 1))
        shift = math.hypot(*(float(rows[step][k]) - float(rows[280][k])
                             for k in ("target_x_mm", "target_y_mm")))
        yield states[step], count, shift


def compare(original, variant):
    output = variant / "withdrawal.mp4"
    if output.exists():
        raise FileExistsError(output)
    model = mj.MjModel.from_xml_path(str(original / "model.xml"))
    data = mj.MjData(model)
    camera = mj.MjvCamera()
    mj.mjv_defaultCamera(camera)
    camera.lookat[:] = [-.19, .47, .955]
    camera.azimuth, camera.elevation, camera.distance = 175, -21, .69
    options = mj.MjvOption()
    options.geomgroup[0] = 0
    options.sitegroup[:] = 0
    font = ImageFont.truetype("DroidSansFallbackFull.ttf", 23)
    numbers = ImageFont.truetype("DejaVuSansMono.ttf", 21)
    command = ["ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "1280x616", "-r", "5", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(output)]
    with mj.Renderer(model, height=480, width=640) as renderer, \
            subprocess.Popen(command, stdin=subprocess.PIPE) as ffmpeg:
        for step, pair in enumerate(zip(samples(original), samples(variant)), start=270):
            canvas = Image.new("RGB", (1280, 616), "#0b1829")
            draw = ImageDraw.Draw(canvas)
            for i, (state, count, shift) in enumerate(pair):
                data.qpos[:] = state[1:1 + model.nq]
                mj.mj_forward(model, data)
                renderer.update_scene(data, camera=camera, scene_option=options)
                x = i * 640
                canvas.paste(Image.fromarray(renderer.render()), (x, 60))
                label = "原始交互" if not i else "调整撤离路径"
                draw.text((x + 20, 30), label, font=font, anchor="lm", fill="#86d8ff" if not i else "#86ecd4")
                draw.text((x + 614, 30), f"STEP {step}   /   {step/20:.2f} s   /   0.25x",
                          font=numbers, anchor="rm", fill="white")
                color = "#ff9479" if count else "#bfd2df"
                draw.text((x + 20, 577), "触壁子步", font=font, anchor="lm", fill=color)
                draw.text((x + 130, 577), str(count), font=numbers, anchor="lm", fill=color)
                draw.text((x + 310, 577), "目标箱水平位移", font=font, anchor="lm", fill="white")
                draw.text((x + 613, 577), f"{shift:.2f} mm", font=numbers, anchor="rm", fill="white")
            draw.line((640, 0, 640, 616), fill="#485971", width=2)
            ffmpeg.stdin.write(canvas.tobytes())
    if ffmpeg.returncode:
        raise subprocess.CalledProcessError(ffmpeg.returncode, command)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("variant", type=Path)
    args = parser.parse_args()
    compare(args.original, args.variant)
