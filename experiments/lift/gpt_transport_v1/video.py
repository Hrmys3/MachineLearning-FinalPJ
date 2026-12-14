"""为 TwoArmTransport 的四视角记录添加逐步判定与双臂接触时间线。"""
import argparse
import csv
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont


SIZE = (1280, 976)
FPS = 20
CAMERAS = ("外部全景", "俯视", "零号臂腕部", "一号臂腕部")
CONTACTS = (("a_grasp", "零号臂", "#76ccff"), ("b_grasp", "一号臂", "#ffca77"))
CHECKS = (
    ("trash_in_bin", "杂物归箱"),
    ("payload_in_bin", "工具归箱"),
    ("native_success", "原生成功"),
    ("released_success", "释放后成功"),
)


def read_steps(directory):
    with (directory / "steps.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or len(list((directory / "frames").glob("*.png"))) != len(rows):
        raise ValueError("Each CSV row requires a camera frame, including step 0")
    for step, row in enumerate(rows):
        if int(row["step"]) != step:
            raise ValueError(f"Missing or out-of-order step {step}")
        for key, *_ in CONTACTS + CHECKS:
            if row[key] not in ("0", "1"):
                raise ValueError(f"Invalid {key} at step {step}")
    return rows


def draw_views(canvas, draw, source, label):
    with Image.open(source) as image:
        if image.size != (640, 640):
            raise ValueError(f"Expected four 320 x 320 views in {source}")
        for index, name in enumerate(CAMERAS):
            row, col = divmod(index, 2)
            x, y = 24 + 432 * col, 78 + 450 * row
            draw.text((x, y), name, font=label, anchor="lm", fill="#d6e8fc")
            left, top = col * 320, row * 320
            camera = image.crop((left, top, left + 320, top + 320))
            canvas.paste(camera.resize((416, 416), Image.Resampling.BILINEAR), (x, y + 18))


def render(source, row, last, trail, fonts):
    title, label, small, clock = fonts
    step = int(row["step"])
    canvas = Image.new("RGB", SIZE, "#0b1829")
    draw = ImageDraw.Draw(canvas)
    draw.text((24, 32), "双臂协同搬运", font=title, anchor="lm", fill="white")
    draw.text((232, 33), "GPT-Direct   /   TwoArmTransport", font=small, anchor="lm", fill="#aec8de")
    draw.text((1256, 32), f"Step {step:03d} / {last}    {step / FPS:.2f} s",
              font=clock, anchor="rm", fill="#85ecdf")
    draw.line((24, 58, 1256, 58), fill="#304760", width=2)
    draw_views(canvas, draw, source, label)

    draw.rounded_rectangle((898, 100, 1256, 960), radius=15, fill="#14273e")
    draw.text((922, 144), "双指接触工具", font=title, anchor="lm", fill="white")
    timeline = ImageDraw.Draw(trail)
    position = 309 * step // max(1, last)
    previous = 309 * max(0, step - 1) // max(1, last)
    for i, (key, name, color) in enumerate(CONTACTS):
        y = 210 + 106 * i
        touching = row[key] == "1"
        draw.text((922, y), name, font=label, anchor="lm", fill=color)
        draw.text((1232, y), "接触" if touching else "未接触", font=label, anchor="rm",
                  fill=color if touching else "#a0afc3")
        # The two strips accumulate only the observations seen up to this frame.
        if touching:
            timeline.rectangle((previous, 106 * i, position, 106 * i + 19), fill=color)
        canvas.paste(trail.crop((0, 106 * i, 310, 106 * i + 20)), (922, y + 28))
        cursor = 922 + position
        draw.line((cursor, y + 25, cursor, y + 50), fill="white", width=2)
    draw.text((922, 397), "0 s", font=small, anchor="lm", fill="#a0afc3")
    draw.text((1232, 397), f"{last / FPS:.2f} s", font=small, anchor="rm", fill="#a0afc3")
    draw.line((922, 447, 1232, 447), fill="#344e66", width=2)
    draw.text((922, 509), "当前判定", font=title, anchor="lm", fill="white")
    for i, (key, name) in enumerate(CHECKS):
        y = 597 + 96 * i
        passed = row[key] == "1"
        color = "#6ee6c4" if passed else "#b2bfd1"
        draw.text((922, y), name, font=label, anchor="lm", fill="#d6e8fc")
        draw.ellipse((1142, y - 5, 1152, y + 5), fill=color)
        draw.text((1232, y), "达标" if passed else "未达标", font=label, anchor="rm", fill=color)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--font", default="DroidSansFallbackFull.ttf", help="Chinese font file")
    args = parser.parse_args()
    output = args.episode / "replay.mp4"
    if output.exists():
        raise FileExistsError(output)
    rows = read_steps(args.episode)
    fonts = (ImageFont.truetype(args.font, 29), ImageFont.truetype(args.font, 21),
             ImageFont.truetype("DejaVuSans.ttf", 18), ImageFont.truetype("DejaVuSansMono.ttf", 22))
    trail = Image.new("RGB", (310, 126), "#304760")
    with TemporaryDirectory(dir=args.episode) as temporary:
        movie = Path(temporary) / "render.mp4"
        command = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(movie)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for step, row in enumerate(rows):
                source = args.episode / "frames" / f"{step:04d}.png"
                image = render(source, row, len(rows) - 1, trail, fonts)
                encoder.stdin.write(image.tobytes())
        if encoder.returncode:
            raise subprocess.CalledProcessError(encoder.returncode, command)
        output.hardlink_to(movie)
    print(output)


if __name__ == "__main__":
    main()
