"""Render the recorded TwoArmPegInHole frames and post-run measurements at 20 Hz."""
import argparse
import csv
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont


SIZE = (1088, 796)
FPS = 20
METRICS = (
    ("axis_error_mm", "轴心误差", " mm"),
    ("angle_deg", "轴线夹角", "°"),
    ("clearance_mm", "几何余量", " mm"),
    ("protrusion_mm", "穿出长度", " mm"),
)
CHECKS = (
    ("native_success", "原生判定", "成功", "未达标"),
    ("through", "严格几何判定", "已贯穿", "未贯穿"),
    ("peg_plate_contact", "销与孔板", "接触", "无接触"),
)


def measurement(row, key, unit):
    if not row[key] and key in ("clearance_mm", "protrusion_mm"):
        return "—"
    # Before alignment the infinite axis can intersect the plate outside the opening.
    # Its signed projection is not the length of a physically protruding peg.
    if key == "protrusion_mm" and row["through"] != "1":
        return "—"
    if key == "clearance_mm" and float(row[key]) <= 0:
        return "—"
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError(f"Invalid {key} at step {row['step']}")
    return f"{value:.2f}{unit}"


def render(path, row, last, fonts):
    step = int(row["step"])
    frame = Image.new("RGB", SIZE, "#0b1829")
    draw = ImageDraw.Draw(frame)
    title, label, small, number, clock = fonts
    draw.text((24, 31), "双臂销孔装配", font=title, anchor="lm", fill="white")
    draw.text((238, 32), "GPT-Direct   /   TwoArmPegInHole", font=small, anchor="lm", fill="#9cb7d2")
    draw.text((1064, 32), f"Step {step:03d} / {last}    {step / FPS:.2f} s",
              font=clock, anchor="rm", fill="#85ecdf")
    draw.rectangle((24, 61, 1064, 65), fill="#2c425b")
    if step:
        draw.rectangle((24, 61, 24 + int(1040 * step / last), 65), fill="#53dbc6")

    with Image.open(path) as pair:
        if pair.size != (768, 384):
            raise ValueError(f"Expected two 384 x 384 views in {path}")
        for i, name in enumerate(("外部全景", "局部近景")):
            x = 24 + 528 * i
            draw.text((x, 89), name, font=label, anchor="lm", fill="#daebff")
            crop = pair.crop((384 * i, 0, 384 * (i + 1), 384))
            frame.paste(crop.resize((512, 512), Image.Resampling.BILINEAR), (x, 112))

    for i, (key, name, unit) in enumerate(METRICS):
        x = 24 + i * 264
        draw.text((x, 654), name, font=label, anchor="lm", fill="#aec8e3")
        draw.text((x, 693), measurement(row, key, unit), font=number, anchor="lm", fill="white")
    draw.line((24, 725, 1064, 725), fill="#324861", width=2)
    for i, (key, name, yes, no) in enumerate(CHECKS):
        if row[key] not in ("0", "1"):
            raise ValueError(f"Expected 0 or 1 for {key} at step {step}")
        active = row[key] == "1"
        active_color = "#ffc371" if key == "peg_plate_contact" else "#65e4cc"
        color = active_color if active else "#b4c1d2"
        x = 24 + i * 352
        draw.text((x, 759), name, font=label, anchor="lm", fill="#dbe6f2")
        draw.ellipse((x + 163, 754, x + 173, 764), fill=color)
        draw.text((x + 184, 759), yes if active else no, font=label, anchor="lm", fill=color)
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--font", default="DroidSansFallbackFull.ttf", help="Chinese font file")
    args = parser.parse_args()
    output = args.episode / "replay.mp4"
    if output.exists():
        raise FileExistsError(output)
    with (args.episode / "steps.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    frames = args.episode / "frames"
    last = len(rows) - 1
    if last <= 0 or len(list(frames.glob("*.png"))) != len(rows):
        raise ValueError("Expected one camera pair per CSV row, including the initial state")
    fonts = (ImageFont.truetype(args.font, 30), ImageFont.truetype(args.font, 21),
             ImageFont.truetype("DejaVuSans.ttf", 18), ImageFont.truetype("DejaVuSans-Bold.ttf", 27),
             ImageFont.truetype("DejaVuSansMono.ttf", 21))
    # Stream frames, then publish only the completed video without replacing prior evidence.
    with TemporaryDirectory(dir=args.episode) as temporary:
        movie = Path(temporary) / "render.mp4"
        command = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(movie)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for step, row in enumerate(rows):
                if int(row["step"]) != step:
                    raise ValueError(f"Missing or out-of-order step {step}")
                image = render(frames / f"{step:04d}.png", row, last, fonts)
                encoder.stdin.write(image.tobytes())
        if encoder.returncode:
            raise subprocess.CalledProcessError(encoder.returncode, command)
        output.hardlink_to(movie)
    print(output)


if __name__ == "__main__":
    main()
