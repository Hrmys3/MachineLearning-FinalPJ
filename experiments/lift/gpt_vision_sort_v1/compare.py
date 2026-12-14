"""Synchronize original camera streams for three randomized scenes and three matched interventions."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont

from video import read_logs, policy_view, BLOCKS, PHASES, DARK, MINT, MUTED, WHITE, PANEL


def load(paths):
    configs = [json.loads((p / "config.json").read_text()) for p in paths]
    if len({c["seed"] for c in configs[:3]}) != 3:
        raise ValueError("Expected three different seeds")
    for i, c in enumerate(configs):
        if c["policy"] != {4: "blind", 5: "recover"}.get(i, "tracking") or bool(c["offset_steps"]) != (i in (3, 5)):
            raise ValueError("Expected three standard trials, then shifted camera, frozen aim and fast retry")
        for name in ("source/scene.py", "source/score.py", "source/controller.py", "source/run.py"):
            if i == 5 and name in ("source/controller.py", "source/run.py"):
                continue
            if c["hashes"][name] != configs[0]["hashes"][name]:
                raise ValueError(f"Inconsistent {name}")
        if i >= 3 and c["hashes"]["model.mjb"] != configs[0]["hashes"]["model.mjb"]:
            raise ValueError("Intervention scene differs from the first trial")
    logs = [read_logs(path) for path in paths]
    if len({len(rows) for rows, _ in logs}) != 1:
        raise ValueError("Mismatched episode lengths")
    return configs, logs


def compare(paths, output):
    if output.exists():
        raise FileExistsError(output)
    configs, logs = load(paths)
    last = len(logs[0][0])-1
    title = ImageFont.truetype("DroidSansFallbackFull.ttf", 28)
    label = ImageFont.truetype("DroidSansFallbackFull.ttf", 21)
    small = ImageFont.truetype("DroidSansFallbackFull.ttf", 17)
    number = ImageFont.truetype("DejaVuSansMono.ttf", 22)
    names = ["视觉跟踪"]*3 + ["相机偏移后重试", "搬运时固定落点", "相机偏移后短路径重试"]
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "comparison.mp4"
        command = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", "1224x1080", "-r", "10", "-i", "-", "-c:v", "libx264", "-threads", "2",
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for step in range(0, last+1, 2):
                frame = Image.new("RGB", (1224, 1080), DARK)
                draw = ImageDraw.Draw(frame)

                def text(x, y, s, font=label, color=WHITE, anchor="lm"):
                    draw.text((x, y), s, font=font, fill=color, anchor=anchor)

                text(20, 33, "动态视觉分拣", title)
                text(230, 34, "上排为随机初态，下排与左上共用初态", label, MUTED)
                text(1204, 33, f"Step {step:03d} / {last}   {step/20:.2f} s", number, MINT, "rm")
                draw.line((20, 62, 1204, 62), fill="#354d65", width=3)
                draw.line((20, 62, 20+1184*step/last, 62), fill=MINT, width=3)
                for idx, (root, (rows, decisions)) in enumerate(zip(paths, logs)):
                    x, y = 20+400*(idx%3), 78+498*(idx//3)
                    draw.rounded_rectangle((x, y, x+383, y+484), radius=12, fill=PANEL)
                    text(x+12, y+24, names[idx])
                    text(x+368, y+24, f"#{configs[idx]['seed']}", number, MINT, "rm")
                    view, _ = policy_view(root, step, decisions)
                    frame.paste(view.resize((384, 384), Image.Resampling.LANCZOS), (x, y+48))
                    d = decisions[step] if step < last else None
                    phase = PHASES[d["phase"]] if d else "结束"
                    target = d["target"] if d else None
                    if target is not None:
                        text(x+12, y+457, BLOCKS[target][0], small, BLOCKS[target][1])
                    text(x+67, y+457, phase, small)
                    text(x+239, y+457, "同色箱内", small, MUTED)
                    text(x+372, y+457, f"{sum(rows[step]['inside'])}/3", number, MINT, "rm")
                encoder.stdin.write(frame.tobytes())
        if encoder.returncode:
            raise subprocess.CalledProcessError(encoder.returncode, command)
        output.hardlink_to(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", nargs=6, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    compare(args.episodes, args.output)
