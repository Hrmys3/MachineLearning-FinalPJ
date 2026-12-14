"""从 TwoArmTransport 的原始状态重绘工具交接，四倍慢放，不插值或推进仿真。"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import mujoco
from PIL import Image, ImageDraw, ImageFont


def frames(episode, start, end, font):
    model = mujoco.MjModel.from_xml_path(str(episode / "model.xml"))
    model.vis.global_.offwidth, model.vis.global_.offheight = 960, 504
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, camera)
    camera.lookat[:] = [0, 0, 1.055]
    camera.distance, camera.azimuth, camera.elevation = 0.44, 180, -12
    options = mujoco.MjvOption()
    options.geomgroup[0] = 0  # Hide robosuite collision proxies.
    label = ImageFont.truetype(font, 26)
    clock = ImageFont.truetype("DejaVuSansMono.ttf", 23)
    with (episode / "steps.csv").open(newline="") as stream:
        rows = {int(row["step"]): row for row in csv.DictReader(stream)}
    with (episode / "states.jsonl").open() as stream:
        states = {row["step"]: row["sim_state"] for row in map(json.loads, stream)
                  if start <= row["step"] <= end}

    with mujoco.Renderer(model, 504, 960) as renderer:
        for step in range(start, end + 1):
            row, state = rows[step], states[step]
            data.time = state[0]
            data.qpos[:] = state[1:1 + model.nq]
            data.qvel[:] = state[1 + model.nq:]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera, scene_option=options)
            canvas = Image.new("RGB", (960, 640), "#0b1829")
            canvas.paste(Image.fromarray(renderer.render()), (0, 64))
            draw = ImageDraw.Draw(canvas)
            draw.text((24, 32), "双臂工具交接", font=label, anchor="lm", fill="white")
            draw.ellipse((207, 29, 213, 35), fill="#85ecdf")
            draw.text((240, 32), "四倍慢放", font=label, anchor="lm", fill="white")
            draw.text((936, 32), f"Step {step:03d}    {data.time:.2f} s",
                      font=clock, anchor="rm", fill="#85ecdf")
            for x, name, key, color in ((242, "零号臂", "a_grasp", "#76ccff"),
                                        (718, "一号臂", "b_grasp", "#ffca77")):
                active = row[key] == "1"
                status = "双指接触工具" if active else "未形成双指接触"
                draw.text((x, 604), f"{name}   {status}", font=label, anchor="mm",
                          fill=color if active else "#abbcd1")
            yield canvas.tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--start", type=int, default=190)
    parser.add_argument("--end", type=int, default=245)
    parser.add_argument("--font", default="DroidSansFallbackFull.ttf")
    args = parser.parse_args()
    if not 0 <= args.start <= args.end:
        parser.error("Expected 0 <= start <= end")
    output = args.episode / "handoff.mp4"
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=args.episode) as temporary:
        movie = Path(temporary) / "render.mp4"
        command = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", "960x640", "-r", "5", "-i", "-", "-vf", "fps=20", "-c:v", "libx264",
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(movie)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for frame in frames(args.episode, args.start, args.end, args.font):
                encoder.stdin.write(frame)
        if encoder.returncode:
            raise subprocess.CalledProcessError(encoder.returncode, command)
        output.hardlink_to(movie)
    print(output)


if __name__ == "__main__":
    main()
