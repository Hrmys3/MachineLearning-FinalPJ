"""Render a synchronized quarter-speed replay of the four measured ColorPour runs."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import mujoco as mj
from PIL import Image, ImageDraw, ImageFont

from video import camera, read_rows, WHITE, MUTED, MINT, RED, BALLS


CASES = (("timed", False, "分时倾倒并抬腕"), ("uniform", True, "三球滚动阻力相同"),
         ("fast", False, "提前翻腕"), ("low", False, "省略额外抬腕"))
SIZE = (1280, 968)
FIRST, LAST = 156, 235


def render(path, folder, case):
    model = mj.MjModel.from_binary_path(str(path / "model.mjb"))
    data = mj.MjData(model)
    options = mj.MjvOption()
    options.geomgroup[0] = 0
    options.sitegroup[:] = 0
    view = camera(178, -32, .565, [.073, 0, .944])
    with mj.Renderer(model, 240, 444) as renderer, (path / "states.jsonl").open() as stream:
        for step, line in enumerate(stream):
            if step < FIRST:
                continue
            if step > LAST:
                break
            state = json.loads(line)
            if step != state["step"]:
                raise ValueError("Nonconsecutive trajectory")
            raw = state["sim_state"]
            data.time, data.qpos[:], data.qvel[:] = raw[0], raw[1:1+model.nq], raw[1+model.nq:]
            mj.mj_forward(model, data)
            renderer.update_scene(data, camera=view, scene_option=options)
            image = Image.fromarray(renderer.render())
            image.save(folder / f"{case}_{step}.png", compress_level=1)


def combine(folder, output, rows):
    title = ImageFont.truetype("DroidSansFallbackFull.ttf", 31)
    label = ImageFont.truetype("DroidSansFallbackFull.ttf", 22)
    small = ImageFont.truetype("DroidSansFallbackFull.ttf", 19)
    num = ImageFont.truetype("DejaVuSansMono.ttf", 21)
    command = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", "5", "-i", "-",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for step in range(FIRST, LAST+1):
            frame = Image.new("RGB", SIZE, "#0b1829")
            draw = ImageDraw.Draw(frame)

            def text(x, y, value, font=label, color=WHITE, anchor="lm"):
                draw.text((x, y), value, font=font, fill=color, anchor=anchor)

            text(24, 37, "三色移动分箱", title)
            text(265, 38, "同一初态，四组动作与物理条件对照", label, MUTED)
            text(1256, 38, f"0.25x     {step/20:.2f} s", num, MINT, "rm")
            draw.line((24, 70, 1256, 70), fill="#344963", width=3)
            draw.line((24, 70, 24+1232*(step-FIRST)/(LAST-FIRST), 70), fill=MINT, width=3)
            for j, (case, _, name) in enumerate(CASES):
                x, y = 24+624*(j%2), 86+442*(j//2)
                row = rows[j][step]
                color = MINT if not j else WHITE
                draw.rounded_rectangle((x, y, x+607, y+425), radius=10, fill="#14273e")
                text(x+14, y+24, name, label, color)
                text(x+360, y+24, f"{row['tilt_deg']:.1f}°", num, WHITE, "rm")
                text(x+500, y+24, "当前同色箱内", small, WHITE, "rm")
                text(x+591, y+24, f'{sum(row["inside"])} / 3', num, WHITE, "rm")
                with Image.open(folder / f"{case}_{step}.png") as picture:
                    frame.paste(picture.resize((608, 329), Image.Resampling.LANCZOS), (x, y+48))
                text(x+12, y+400, "离锅", small, MUTED)
                for i, (_, c) in enumerate(BALLS):
                    stamp = row["exit"][i]
                    text(x+66+112*i, y+400, "--" if stamp is None else f"{stamp/1000:.3f}s", num, c)
                wrong = any(int(row[f"wrong_box_{i}"]) for i in range(3))
                status = "曾碰异色箱或误入" if wrong else ("有异常接触" if row["collision_steps"] else "无异常接触")
                text(x+591, y+400, status, small, RED if wrong or row["collision_steps"] else MINT, "rm")
            encoder.stdin.write(frame.tobytes())
    if encoder.returncode:
        raise subprocess.CalledProcessError(encoder.returncode, command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for case, _, _ in CASES:
        parser.add_argument(case, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    reference = json.loads((args.timed / "config.json").read_text())
    rows = []
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        folder = Path(tmp)
        for case, uniform, _ in CASES:
            path = getattr(args, case)
            config = json.loads((path / "config.json").read_text())
            if config["plan"] != ("timed" if uniform else case) or config["uniform"] != uniform:
                raise ValueError(f"Expected {case} run")
            for name in ("initial.npy", "source/score.py", "source/scene.py", "source/motion.py"):
                if config["hashes"][name] != reference["hashes"][name]:
                    raise ValueError(f"Incompatible {name}")
            rows.append(read_rows(path))
            render(path, folder, case)
            print(case, flush=True)
        combine(folder, folder / "comparison.mp4", rows)
        args.output.hardlink_to(folder / "comparison.mp4")


if __name__ == "__main__":
    main()
