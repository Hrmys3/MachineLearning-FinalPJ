"""并排回放 Panda 前视和策略收到的 RGB 帧，以决策日志标注检测与预测目标。"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import mujoco as mj
from PIL import Image, ImageDraw, ImageFont


FPS, VIEW, INPUT_PERIOD = 20, 400, 2
SIZE = (1360, 1088)
BLOCKS = (("黄色", "#ffd265"), ("蓝色", "#69c6ff"), ("绿色", "#a0ec78"))
WHITE, MUTED, MINT, RED = "#ecf4ff", "#acc2d8", "#70e7cc", "#ff898e"
DARK, PANEL, AIM = "#0b1829", "#14273e", "#ff7dd9"
PHASES = {
    "scan": "扫描场景", "approach": "接近方块", "descend": "下探",
    "close": "闭合夹爪", "lift": "抬升方块", "carry": "搬运方块",
    "track": "跟踪移动箱", "release": "释放方块", "retreat": "撤回夹爪",
    "retry": "重试", "park": "回到待机位", "done": "结束动作",
}


def read_logs(root):
    with (root / "steps.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    with (root / "decisions.jsonl").open() as stream:
        decisions = list(map(json.loads, stream))
    if not rows or len(rows) != len(decisions) + 1:
        raise ValueError("Expected one pre-action decision per control step and a terminal CSV row")
    collisions = 0
    for step, row in enumerate(rows):
        if int(row["step"]) != step:
            raise ValueError(f"Missing or out-of-order CSV step {step}")
        if step < len(decisions) and decisions[step]["step"] != step:
            raise ValueError(f"Missing or out-of-order decision {step}")
        collisions += int(row["collision"])
        row["collision_steps"] = collisions
        row["retain_s"] = float(row["retain_s"])
        for key in ("lifted", "landed", "inside"):
            row[key] = [int(row[f"{key}_{i}"]) for i in range(3)]
        row["speed"] = [float(row[f"speed_{i}"]) for i in range(3)]
    return rows, decisions


def marker(draw, x, y, kind, color, size):
    """Outline the markers for contrast on both bright and dark backgrounds."""
    for ink, width in ((DARK, 6), (color, 3)):
        if kind == "block":
            draw.rectangle((x-size, y-size, x+size, y+size), outline=ink, width=width)
        elif kind == "bin":
            draw.ellipse((x-size, y-size, x+size, y+size), outline=ink, width=width)
        else:
            for sign in (-1, 1):
                draw.line((x+4*sign, y, x+size*sign, y), fill=ink, width=width)
                draw.line((x, y+4*sign, x, y+size*sign), fill=ink, width=width)


def policy_view(root, step, decisions):
    observed = step - step % INPUT_PERIOD
    path = root / "frames" / f"{observed:04d}.png"
    if observed == len(decisions) and observed and not path.exists():
        observed -= INPUT_PERIOD
        path = root / "frames" / f"{observed:04d}.png"
    with Image.open(path) as image:
        if image.size != (320, 320):
            raise ValueError(f"Expected a 320 x 320 policy image in {path}")
        view = image.convert("RGB").resize((640, 640), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(view)

    def plot(point, kind, color, size):
        if point is not None:
            u, v = point
            marker(draw, round(2*u + .5), round(2*v + .5), kind, color, size)

    # Match the detections to their saved image. The action may have a more recent aim.
    if observed < len(decisions):
        source = decisions[observed]
        for i, (_, color) in enumerate(BLOCKS):
            plot(source["blocks_px"][i], "block", color, 19)
            plot(source["bins_px"][i], "bin", color, 15)
    if step < len(decisions):
        plot(decisions[step]["aim_px"], "aim", AIM, 24)
    return view, observed


def compose(scene, policy, observed, row, decision, step, last, fonts):
    title, label, number, small = fonts
    canvas = Image.new("RGB", SIZE, DARK)
    draw = ImageDraw.Draw(canvas)

    def text(x, y, value, font=label, color=WHITE, anchor="lm"):
        draw.text((x, y), value, font=font, fill=color, anchor=anchor)

    text(26, 34, "LEVEL 09", number, MINT)
    text(175, 33, "单臂视觉分拣", title)
    text(400, 34, "Panda   /   RGB", number, MUTED)
    text(1334, 34, f"Step {step:03d} / {last}    {step / FPS:.2f} s", number, MINT, "rm")
    draw.line((26, 62, 1334, 62), fill="#304760", width=3)
    draw.line((26, 62, 26 + 1308 * step // max(1, last), 62), fill=MINT, width=3)
    text(26, 89, "前视回放")
    text(146, 89, f"Step {step:03d}", small, MUTED)
    text(456, 89, "当前在对应箱")
    text(666, 89, f"{sum(row['inside'])} / 3", number, MINT, "rm")
    text(694, 89, "策略输入")
    text(804, 89, f"RGB {observed:03d}", small, MUTED)
    for x, name, kind in ((970, "方块", "block"), (1076, "移动箱", "bin"), (1220, "预测目标", "aim")):
        marker(draw, x, 89, kind, AIM if kind == "aim" else WHITE, 10)
        text(x+19, 89, name)
    canvas.paste(scene.resize((640, 640), Image.Resampling.LANCZOS), (26, 112))
    canvas.paste(policy, (694, 112))

    for left in (26, 694):
        draw.rounded_rectangle((left, 768, left+640, 1064), radius=16, fill=PANEL)
    phase = PHASES[decision["phase"]] if decision else "本轮结束"
    target = decision["target"] if decision else None
    aim = decision["aim_px"] if decision else None
    action = decision["action"] if decision else None
    text(48, 806, "当前阶段", label, MUTED)
    text(164, 806, phase, title)
    text(440, 806, "目标方块", label, MUTED)
    name, color = BLOCKS[target] if target is not None else ("无", MUTED)
    text(640, 806, name, label, color, "rm")
    draw.line((48, 839, 644, 839), fill="#36516b")
    text(48, 874, "夹爪命令", label, MUTED)
    grip = "无" if action is None else "闭合" if action[6] > 0 else "张开" if action[6] < 0 else "中性"
    text(164, 874, grip, label, MINT if action else MUTED)
    text(310, 874, "预测目标", label, MUTED)
    coords = f"({aim[0]:.0f}, {aim[1]:.0f}) px" if aim is not None else "--"
    text(640, 874, coords, number, AIM if aim is not None else MUTED, "rm")
    draw.line((48, 906, 644, 906), fill="#36516b")
    text(48, 934, "动作指令", label, MUTED)
    for index, axis in enumerate(("X", "Y", "Z", "Rx", "Ry", "Rz", "Grip")):
        x = 88 + index * 86
        color = MINT if index < 3 else "#94caff" if index < 6 else "#ffce90"
        text(x, 972, axis, small, color, "mm")
        draw.line((x-35, 996, x+35, 996), fill="#3c5874", width=6)
        if action is not None:
            value = action[index]
            draw.line((x, 996, x+round(35 * max(-1, min(1, value))), 996), fill=color, width=6)
        draw.line((x, 989, x, 1003), fill=WHITE)
        text(x, 1029, f"{action[index]:+.2f}" if action is not None else "--", small, WHITE, "mm")

    for x, name in ((763, "方块"), (887, "已抬升"), (992, "已落底"), (1105, "对应箱内"), (1248, "箱速")):
        text(x, 804, name, label, MUTED, "mm")
    for i, (name, color) in enumerate(BLOCKS):
        y = 855 + 55 * i
        draw.line((715, y-27, 1313, y-27), fill="#36516b")
        if target == i:
            draw.rounded_rectangle((715, y-23, 1313, y+23), radius=8, fill="#213e56")
        draw.rounded_rectangle((727, y-9, 745, y+9), radius=3, fill=color)
        text(758, y, name, label, color)
        for x, key in ((887, "lifted"), (992, "landed"), (1105, "inside")):
            if row[key][i]:
                draw.ellipse((x-12, y-12, x+12, y+12), fill=MINT)
                draw.line((x-6, y, x-2, y+4, x+6, y-5), fill=DARK, width=3)
            else:
                draw.line((x-7, y, x+7, y), fill=MUTED, width=3)
        speed = row["speed"][i]
        text(1311, y, f"{speed:+.1f} mm/s", small, color if abs(speed) >= 40 else MUTED, "rm")
    draw.line((715, 992, 1313, 992), fill="#36516b")
    text(718, 1027, "连续留箱")
    text(975, 1027, f"{row['retain_s']:.2f} / 2 s", number, MINT if row["retain_s"] >= 2 else WHITE, "rm")
    text(1051, 1027, "累计碰撞步数")
    text(1308, 1027, str(row["collision_steps"]), number, RED if row["collision_steps"] else MINT, "rm")
    return canvas


def frames(root, rows, decisions, steps, font):
    model = mj.MjModel.from_binary_path(str(root / "model.mjb"))
    data = mj.MjData(model)
    model.vis.global_.offwidth = max(VIEW, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(VIEW, model.vis.global_.offheight)
    options = mj.MjvOption()
    options.geomgroup[0] = 0
    options.sitegroup[:] = 0
    camera = mj.MjvCamera()
    mj.mjv_defaultCamera(camera)
    camera.azimuth, camera.elevation, camera.distance = 142, -36, 1.17
    camera.lookat[:] = [-.025, 0, .906]
    fonts = (ImageFont.truetype(font, 30), ImageFont.truetype(font, 21),
             ImageFont.truetype("DejaVuSansMono.ttf", 22), ImageFont.truetype("DejaVuSansMono.ttf", 19))
    selected = set(steps)
    with (root / "states.jsonl").open() as stream, mj.Renderer(model, VIEW, VIEW) as renderer:
        for step, line in enumerate(stream):
            if step not in selected:
                continue
            entry = json.loads(line)
            state = entry["sim_state"]
            if entry["step"] != step or len(state) != 1 + model.nq + model.nv:
                raise ValueError(f"Unexpected state at step {step}")
            data.time = state[0]
            data.qpos[:] = state[1:model.nq + 1]
            data.qvel[:] = state[model.nq + 1:]
            mj.mj_forward(model, data)
            renderer.update_scene(data, camera, scene_option=options)
            scene = Image.fromarray(renderer.render())
            policy, observed = policy_view(root, step, decisions)
            decision = decisions[step] if step < len(decisions) else None
            yield compose(scene, policy, observed, rows[step], decision, step, len(rows) - 1, fonts)
            if step == steps[-1]:
                return
    raise ValueError("Missing final state in states.jsonl")


def encode(images, path, stride):
    command = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", f"{FPS}/{stride}", "-i", "-",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for image in images:
            encoder.stdin.write(image.tobytes())
    if encoder.returncode:
        raise subprocess.CalledProcessError(encoder.returncode, command)


def make_gif(movie, stride):
    palette = movie.with_suffix(".png")
    scale = f"fps={FPS}/{max(2, stride)},scale=800:-2:flags=lanczos"
    base = ["ffmpeg", "-v", "error", "-i", str(movie)]
    subprocess.run(base + ["-vf", f"{scale},palettegen", "-frames:v", "1", str(palette)], check=True)
    subprocess.run(base + ["-i", str(palette), "-lavfi",
                           f"[0:v]{scale}[v];[v][1:v]paletteuse=dither=bayer:diff_mode=rectangle",
                           "-loop", "0", str(movie.with_suffix(".gif"))], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path, help="实验记录目录")
    parser.add_argument("--stride", type=int, default=2, help="每隔多少步渲染一次，播放帧率同步缩放")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preview", type=int, metavar="STEP", help="只输出指定步骤的 PNG")
    mode.add_argument("--gif", action="store_true", help="在 MP4 之外生成同名循环 GIF")
    parser.add_argument("--output", type=Path, help="指定新文件，默认写入实验目录")
    parser.add_argument("--font", default="DroidSansFallbackFull.ttf", help="中文字体")
    args = parser.parse_args()
    preview = args.preview is not None
    output = args.output or args.episode / (f"preview_{args.preview:04d}.png" if preview else "replay.mp4")
    if output.suffix.lower() != (".png" if preview else ".mp4"):
        parser.error("Expected a .png preview or .mp4 replay path")
    targets = [output, output.with_suffix(".gif")] if args.gif else [output]
    for target in targets:
        if target.exists():
            raise FileExistsError(target)
    rows, decisions = read_logs(args.episode)
    if args.stride < 1 or preview and not 0 <= args.preview < len(rows):
        parser.error(f"Expected stride >= 1 and preview step in [0, {len(rows) - 1}]")
    steps = [args.preview] if preview else list(range(0, len(rows), args.stride))
    if not preview:
        steps[-1] = len(rows) - 1
    images = frames(args.episode, rows, decisions, steps, args.font)
    with TemporaryDirectory(dir=output.parent) as temporary:
        path = Path(temporary) / output.name
        if preview:
            for image in images:
                image.save(path)
        else:
            encode(images, path, args.stride)
        output.hardlink_to(path)
        print(output)
        if args.gif:
            make_gif(path, args.stride)
            gif = output.with_suffix(".gif")
            gif.hardlink_to(path.with_suffix(".gif"))
            print(gif)


if __name__ == "__main__":
    main()
