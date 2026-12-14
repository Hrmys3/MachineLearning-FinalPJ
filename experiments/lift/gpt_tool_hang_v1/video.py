"""Render a 20 Hz ToolHang replay from saved camera pairs and the completed step log."""
import argparse
import csv
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont


FPS = 20
SIZE = (1088, 744)
CHECKS = (
    ("frame_assembled", "Frame assembled"),
    ("tool_hung", "Tool hung"),
    ("native_success", "Native success"),
    ("released_success", "Released success"),
)


def render(path, row, last, fonts):
    step = int(row["step"])
    command = float(row["gripper_command"]) if step else 0.0
    if not -1 <= command <= 1:
        raise ValueError(f"Invalid gripper command at step {step}")
    grip = "Close" if command > 0 else "Open" if command < 0 else "Neutral"
    regular, heading, number = fonts
    frame = Image.new("RGB", SIZE, "#0d1b2b")
    draw = ImageDraw.Draw(frame)
    draw.text((24, 14), "GPT-Direct   /   ToolHang", font=heading, fill="#ffffff")
    draw.text((1064, 19), f"Step {step:03d} / {last}    {step / FPS:.2f} s",
              font=number, anchor="ra", fill="#80e6d9")
    with Image.open(path) as pair:
        if pair.size != (768, 384):
            raise ValueError(f"Expected two 384 x 384 views in {path}")
        for i, name in enumerate(("External camera", "Wrist camera")):
            x = 24 + 528 * i
            draw.text((x, 60), name, font=regular, fill="#c0cfe4")
            view = pair.crop((384 * i, 0, 384 * (i + 1), 384))
            frame.paste(view.resize((512, 512), Image.Resampling.BILINEAR), (x, 96))
    label = f"{grip} ({command:+.2f})" if step else "Initial"
    draw.text((1064, 60), f"Command   {label}", font=regular, anchor="ra", fill="#ffffff")
    for i, (key, title) in enumerate(CHECKS):
        if row[key] not in ("0", "1"):
            raise ValueError(f"Expected 0/1 for {key} at step {step}")
        passed = row[key] == "1"
        x = 24 + 264 * i
        draw.text((x, 626), title, font=regular, fill="#c0cfe4")
        draw.text((x, 658), "Yes" if passed else "No", font=heading,
                  fill="#61e3c3" if passed else "#f7cc8e")
    draw.rectangle((24, 716, 1064, 722), fill="#324761")
    if step:
        draw.rectangle((24, 716, 24 + int(1040 * step / last), 722), fill="#61e3c3")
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
    last = len(rows) - 1
    if last <= 0 or last % 5 or len(list(frames.glob("*.png"))) != len(rows):
        raise ValueError("Expected an initial frame and complete five-step blocks matching the CSV")
    fonts = (ImageFont.truetype("DejaVuSans.ttf", 20), ImageFont.truetype("DejaVuSans-Bold.ttf", 28),
             ImageFont.truetype("DejaVuSansMono.ttf", 21))
    # Stream the frames to keep long experiments within a constant memory budget.
    with TemporaryDirectory(dir=directory) as temporary:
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
