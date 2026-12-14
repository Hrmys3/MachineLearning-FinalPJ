"""合成双臂运锅四机位回放，保留原始逐步读数，以每秒二十帧写入 replay.mp4。"""
import argparse
import csv
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont


FPS = 20
SIZE = (1280, 976)
CAMERAS = ("外部全景", "俯视", "零号臂腕部", "一号臂腕部")
LIGHT, MUTED, GREEN, BLUE, GOLD, RED = (
    "#ebf4ff", "#acc2d8", "#72e6c5", "#80cfff", "#ffcd78", "#ff8986"
)


def read_steps(episode):
    with (episode / "steps.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Empty steps.csv")
    for step, row in enumerate(rows):
        for key in ("step", "balls_inside", "high_streak"):
            row[key] = int(row[key])
        if row["step"] != step:
            raise ValueError(f"Missing or out-of-order step {step}")
        for key in ("a_grasp", "b_grasp", "collision"):
            if row[key] not in ("0", "1"):
                raise ValueError(f"Invalid {key} at step {step}")
            row[key] = row[key] == "1"
        for key in ("height_mm", "tilt_deg", "goal_error_mm", "dx_mm"):
            row[key] = float(row[key])
            if not math.isfinite(row[key]):
                raise ValueError(f"Invalid {key} at step {step}")
        row["frame"] = episode / "frames" / f"{step:04d}.png"
        if not row["frame"].is_file():
            raise FileNotFoundError(row["frame"])
    return rows


def draw_views(canvas, draw, frame, label):
    with Image.open(frame) as source:
        if source.size != (640, 640):
            raise ValueError(f"Expected four 320 x 320 views in {frame}")
        for index, name in enumerate(CAMERAS):
            row, col = divmod(index, 2)
            x, y = 24 + 432 * col, 96 + 450 * row
            draw.text((x, y - 19), name, font=label, anchor="lm", fill=LIGHT)
            left, top = col * 320, row * 320
            view = source.crop((left, top, left + 320, top + 320))
            canvas.paste(view.resize((416, 416), Image.Resampling.BILINEAR), (x, y))


def render(row, last, points, grid, fonts):
    title, label, small, number, large = fonts
    step = row["step"]
    canvas = Image.new("RGB", SIZE, "#0b1829")
    draw = ImageDraw.Draw(canvas)

    def text(x, y, value, font=label, color=LIGHT, anchor="lm"):
        draw.text((x, y), value, font=font, anchor=anchor, fill=color)

    def metric(y, name, value, color, font=number):
        text(918, y, name)
        text(1234, y, value, font, color, "rm")

    text(24, 32, "双臂协同运锅", title)
    text(228, 33, "PotCarry   /   20 Hz", number, MUTED)
    text(1256, 32, f"Step {step:03d} / {last}    {step / FPS:.2f} s", number, GREEN, "rm")
    draw.line((24, 58, 1256, 58), fill="#304760", width=3)
    draw.line((24, 58, 24 + 1232 * step // max(1, last), 58), fill=GREEN, width=3)
    draw_views(canvas, draw, row["frame"], label)
    for top, bottom in ((96, 371), (385, 579), (593, 738), (752, 962)):
        draw.rounded_rectangle((896, top, 1256, bottom), radius=15, fill="#14273e")

    # Plot the observed prefix only, at a fixed time scale for the whole episode.
    height, streak = row["height_mm"], row["high_streak"]
    metric(136, "锅底高度", f"{height:.1f} mm", GREEN if height >= 100 else LIGHT, large)
    for mm, y in grid:
        text(951, y, str(mm), small, MUTED, "rm")
        draw.line((960, y, 1234, y), fill="#47647e", width=2)
    x, y = points[step]
    if step:
        draw.line(points[:step + 1], fill=GREEN, width=3)
    draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=LIGHT)
    metric(334, "连续达标步数", f"{streak} / 100", GREEN if streak >= 100 else MUTED)

    # The track follows the pot centre along +X. Its marker alone cannot prove clearance.
    dx = row["dx_mm"]
    metric(419, "锅心水平位移", f"{dx:+.1f} mm", BLUE)
    draw.rounded_rectangle((925, 459, 1227, 469), radius=5, fill="#3c5874")
    draw.rectangle((1060, 450, 1092, 478), fill=GOLD)
    draw.rectangle((1195, 450, 1217, 478), fill=GREEN)
    x = 946 + round(max(-20, min(270, dx)) * 1.04)
    draw.ellipse((x - 10, 454, x + 10, 474), fill=BLUE, outline="#0b1829", width=3)
    for center, name, color in ((946, "起点", MUTED), (1076, "障碍", GOLD), (1206, "目标", GREEN)):
        text(center, 499, name, label, color, "mm")
    error = row["goal_error_mm"]
    metric(547, "目标误差", f"{error:.1f} / 10 mm", GREEN if error <= 10 else LIGHT)

    tilt, balls = row["tilt_deg"], row["balls_inside"]
    metric(636, "锅体倾角", f"{tilt:.2f}° / 5°", RED if tilt > 5 else GREEN)
    metric(694, "锅内留球", f"{balls} / 3", GREEN if balls == 3 else RED)
    for i in range(3):
        x = 1033 + 27 * i
        draw.ellipse((x - 9, 685, x + 9, 703), fill=GOLD if i < balls else "#3c5874")

    for y, key, name in ((798, "a_grasp", "零号臂"), (856, "b_grasp", "一号臂")):
        metric(y, name, "双指接触" if row[key] else "未形成双指接触", GREEN if row[key] else MUTED, label)
    draw.line((918, 885, 1234, 885), fill="#344e66", width=2)
    metric(922, "非预期碰撞", "有" if row["collision"] else "无", RED if row["collision"] else GREEN, label)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path, help="含 steps.csv 和从 0000.png 开始的 frames 目录")
    parser.add_argument("--font", default="DroidSansFallbackFull.ttf", help="中文字体路径")
    args = parser.parse_args()
    output = args.episode / "replay.mp4"
    if output.exists():
        raise FileExistsError(output)
    rows = read_steps(args.episode)
    last = rows[-1]["step"]
    fonts = (ImageFont.truetype(args.font, 29), ImageFont.truetype(args.font, 21),
             ImageFont.truetype("DejaVuSansMono.ttf", 16), ImageFont.truetype("DejaVuSansMono.ttf", 23),
             ImageFont.truetype("DejaVuSansMono-Bold.ttf", 29))
    heights = [row["height_mm"] for row in rows]
    low, high = min(-10, min(heights)), max(150, max(heights))

    def chart_y(mm):
        return 294 - round(115 * (mm - low) / (high - low))

    points = [(960 + 274 * i // max(1, last), chart_y(mm)) for i, mm in enumerate(heights)]
    grid = [(mm, chart_y(mm)) for mm in (100, 0)]
    with TemporaryDirectory(dir=args.episode) as temporary:
        movie = Path(temporary) / "render.mp4"
        command = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(movie)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for row in rows:
                canvas = render(row, last, points, grid, fonts)
                encoder.stdin.write(canvas.tobytes())
        if encoder.returncode:
            raise subprocess.CalledProcessError(encoder.returncode, command)
        output.hardlink_to(movie)
    print(output)


if __name__ == "__main__":
    main()
