"""Render archived NutAssemblySquare RGB pairs with post-run diagnostics."""
import argparse
import csv
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont


def render(source, row, last, fonts):
    step = int(row["step"])
    error = float(row["xy_error_mm"])
    command = float(row["gripper_command"]) if step else 0.0
    success = row["native_success"].lower()
    if success not in ("true", "false", "1", "0") or not math.isfinite(error) or not -1 <= command <= 1:
        raise ValueError(f"Invalid diagnostics at step {step}")
    passed = success in ("true", "1")
    grip = "Initial" if not step else "Close" if command > 0 else "Open" if command < 0 else "Neutral"
    regular, bold = fonts
    frame = Image.new("RGB", (1088, 708), "#101d30")
    draw = ImageDraw.Draw(frame)
    draw.text((24, 15), "GPT-Direct  /  Square nut assembly", font=bold, fill="white")
    draw.text((1064, 19), f"Step {step:03d} / {last}     {step / 20:.2f} s", font=regular,
              anchor="ra", fill="#9adfd5")
    with Image.open(source) as pair:
        if pair.size != (768, 384):
            raise ValueError(f"Expected 768 x 384 camera pair in {source}")
        for i, label in enumerate(("External camera", "Wrist camera")):
            x = 24 + i * 528
            draw.text((x, 60), label, font=regular, fill="#b3c7df")
            view = pair.crop((384 * i, 0, 384 * (i + 1), 384))
            frame.paste(view.resize((512, 512), Image.Resampling.BILINEAR), (x, 96))
    draw.text((24, 626), f"Gripper command: {grip}", font=regular, fill="white")
    draw.text((360, 626), f"Hole–peg XY offset: {error:.1f} mm", font=regular, fill="white")
    draw.text((1064, 626), "Native: success" if passed else "Native: unmet", font=regular,
              anchor="ra", fill="#54d9bb" if passed else "#fdd398")
    draw.rectangle((24, 676, 1064, 682), fill="#2c4462")
    if step:
        draw.rectangle((24, 676, 24 + int(1040 * step / last), 682), fill="#54d9bb")
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    directory = parser.parse_args().episode
    output = directory / "replay.mp4"
    if output.exists():
        raise FileExistsError(output)
    with (directory / "steps.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    frames = directory / "frames"
    if len(rows) < 2 or len(list(frames.glob("*.png"))) != len(rows):
        raise ValueError("Expected one camera pair per row, including the initial state")
    fonts = ImageFont.truetype("DejaVuSans.ttf", 21), ImageFont.truetype("DejaVuSans-Bold.ttf", 28)
    # Encode incrementally. Only publish the file after all input and the encoder have succeeded.
    with TemporaryDirectory(dir=directory) as temporary:
        movie = Path(temporary) / "encoded.mp4"
        command = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", "1088x708", "-r", "20", "-i", "-", "-c:v", "libx264",
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(movie)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for step, row in enumerate(rows):
                if int(row["step"]) != step:
                    raise ValueError(f"Missing or out-of-order step {step}")
                image = render(frames / f"{step:04d}.png", row, len(rows) - 1, fonts)
                encoder.stdin.write(image.tobytes())
        if encoder.returncode:
            raise subprocess.CalledProcessError(encoder.returncode, command)
        output.hardlink_to(movie)
    print(output)


if __name__ == "__main__":
    main()
