"""Compare the two recorded release sequences, synchronized in simulation time."""
import argparse
import csv
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont


def compare(first, second, output):
    if output.exists():
        raise FileExistsError(output)
    trials = []
    for root, name in [(first, "verified_steps.csv"), (second, "steps.csv")]:
        with (root / name).open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        if [int(r["step"]) for r in rows] != list(range(501)):
            raise ValueError(f"Expected a complete run at {root}")
        start = next(i for i in range(281, 501) if float(rows[i]["gripper_command"]) < 0)
        trials.append((root, rows, start))

    zh = ImageFont.truetype("DroidSansFallbackFull.ttf", 23)
    title = ImageFont.truetype("DroidSansFallbackFull.ttf", 30)
    num = ImageFont.truetype("DejaVuSansMono.ttf", 22)
    bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 30)
    width, height = 1280, 908
    white, light, teal, amber = "#f4f9ff", "#c1cfe0", "#70ead3", "#ffcd8a"
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "comparison.mp4"
        command = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", f"{width}x{height}", "-r", "20", "-i", "-", "-c:v", "libx264",
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for step in range(260, 501):
                pic = Image.new("RGB", (width, height), "#0b1729")
                draw = ImageDraw.Draw(pic)
                draw.text((20, 16), "外部视角", font=title, fill=white)
                draw.text((420, 16), "腕部视角", font=title, fill=white)
                speed = "0.5x" if step < 360 else "1.0x"
                draw.text((1252, 20), f"ToolHang   {step:03d} / 500    {step/20:05.2f} s    {speed}",
                          anchor="ra", font=num, fill=light)
                for i, (root, rows, start) in enumerate(trials):
                    y = 76 + 402*i
                    row = rows[step]
                    with Image.open(root / "frames" / f"{step:04d}.png") as pair:
                        pic.paste(pair.crop((0, 0, 384, 384)), (20, y))
                        pic.paste(pair.crop((384, 0, 768, 384)), (420, y))
                    draw.rounded_rectangle((820, y, 1260, y+383), 12, fill="#162840")
                    draw.text((846, y+18), ("首轮", "复试")[i], font=title, fill=white)
                    draw.text((1228, y+18), f"#{start:03d}", font=bold, fill=white, anchor="ra")
                    draw.text((1010, y+24), "松手指令", font=zh, fill=light)
                    draw.line((846, y+73, 1234, y+73), fill="#405372", width=2)
                    for j, (label, key, passed) in enumerate([
                        ("孔心到杆轴", "hole_axis_error_mm", float(row["hole_axis_error_mm"]) < 6.75),
                        ("沿杆进入深度", "insertion_mm", 4.5625 < float(row["insertion_mm"]) < 91.25)
                    ]):
                        pos = y+94+54*j
                        draw.text((846, pos), label, font=zh, fill=light)
                        draw.text((1234, pos), f"{float(row[key]):.2f} mm", anchor="ra", font=num,
                                  fill=teal if passed else amber)
                    for j, (label, key) in enumerate([("夹爪脱离工具", "tool_contact"),
                                                     ("挂架装配", "frame_assembled"),
                                                     ("原生成功", "native_success")]):
                        yes = (row[key] == "1") != (key == "tool_contact")
                        pos = y+213+j*52
                        draw.text((846, pos), label, font=zh, fill=light)
                        draw.text((1234, pos), "是" if yes else "否", font=zh, anchor="ra",
                                  fill=teal if yes else amber)
                draw.rectangle((20, 884, 1260, 889), fill="#314866")
                draw.rectangle((20, 884, int(20+1240*(step-260)/240), 889), fill=teal)
                encoder.stdin.write(pic.tobytes() * (2 if step < 360 else 1))
        if encoder.returncode:
            raise subprocess.CalledProcessError(encoder.returncode, command)
        output.hardlink_to(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    compare(args.first, args.second, args.output)
