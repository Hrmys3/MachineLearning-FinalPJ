"""从 model.mjb、states.jsonl 和 steps.csv 离线重绘双臂三色分箱过程。"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import mujoco as mj
from PIL import Image, ImageDraw, ImageFont


FPS, VIEW = 20, 400
SIZE = (1280, 1024)
MIN_GAP_MS = 500
BALLS = (("黄球", "#ffd269"), ("蓝球", "#75caff"), ("绿球", "#a0ea74"))
WHITE, MUTED, MINT, RED = "#ecf4ff", "#acc2d8", "#70e7cc", "#ff898e"


def read_rows(root):
    with (root / "steps.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Empty steps.csv")
    first = {}
    collisions = 0
    precise = all(f"{key}_s_{i}" in rows[0] for key in ("exit", "landed") for i in range(3))
    for step, row in enumerate(rows):
        if int(row["step"]) != step:
            raise ValueError(f"Missing or out-of-order CSV step {step}")
        for key in ("tilt_deg", "pot_z_mm", "retain_s"):
            row[key] = float(row[key])
        row["dual_grasp"] = int(row["dual_grasp"])
        collisions += int(row["collision"])
        row["collision_steps"] = collisions
        row["speed"] = [float(row[f"speed_{i}"]) for i in range(3)]
        row["inside"] = [int(row[f"inside_{i}"]) for i in range(3)]
        # Keep the first observed events even if an intervening step is skipped during rendering.
        for key in ("exit", "landed"):
            for i in range(3):
                if (key, i) not in first and int(row[f"{key}_{i}"]):
                    time = float(row[f"{key}_s_{i}"]) if precise else step / FPS
                    first[key, i] = round(1000 * time)
            row[key] = [first.get((key, i)) for i in range(3)]
        row["precise"] = precise
    return rows


def camera(azimuth, elevation, distance, focus):
    view = mj.MjvCamera()
    mj.mjv_defaultCamera(view)
    view.azimuth, view.elevation, view.distance = azimuth, elevation, distance
    view.lookat[:] = focus
    return view


def compose(views, row, step, last, fonts):
    title, label, number, small = fonts
    canvas = Image.new("RGB", SIZE, "#0b1829")
    draw = ImageDraw.Draw(canvas)

    def text(x, y, value, font=label, color=WHITE, anchor="lm"):
        draw.text((x, y), value, font=font, fill=color, anchor=anchor)

    text(24, 34, "LEVEL 08", number, MINT)
    text(172, 33, "双臂倾倒", title)
    text(324, 34, "三色移动分箱", label, MUTED)
    text(1256, 34, f"Step {step:03d} / {last}    {step / FPS:.2f} s", number, MINT, "rm")
    draw.line((24, 62, 1256, 62), fill="#304760", width=3)
    draw.line((24, 62, 24 + 1232 * step // max(1, last), 62), fill=MINT, width=3)
    text(24, 89, "前视   锅体倾角")
    text(184, 89, f"{row['tilt_deg']:.1f}°", number, BALLS[0][1])
    text(628, 89, f"Z {row['pot_z_mm']:.0f} mm", number, MUTED, "rm")
    text(652, 89, "俯视   对应箱内")
    text(812, 89, f"{sum(row['inside'])} / 3", number, MINT)
    text(988, 89, "连续留箱")
    text(1256, 89, f"{row['retain_s']:.2f} / 2 s", number, MINT if row["retain_s"] >= 2 else WHITE, "rm")
    for x, image in zip((24, 652), views):
        canvas.paste(image.resize((604, 604), Image.Resampling.LANCZOS), (x, 112))

    draw.rounded_rectangle((24, 732, 1256, 958), radius=16, fill="#14273e")
    for x, name in ((90, "球色"), (220, "首次出锅"), (394, "有效触底"), (554, "间隔"),
                    (777, "出锅至触底"), (984, "当前在对应箱"), (1162, "箱体速度")):
        text(x, 759, name, label, MUTED, "mm")
    # All three tracks share the same origin and scale, using only events seen so far.
    now = step * 1000 // FPS
    times = [t for t in row["exit"] + row["landed"] if t is not None]
    start = min(times, default=now)
    stop = now if None in row["landed"] else max(times)
    span = max(300, stop - start)

    def track_x(ms):
        return 661 + round(232 * (ms - start) / span)

    for i, (name, color) in enumerate(BALLS):
        y = 806 + 59 * i
        draw.line((45, y - 29, 1235, y - 29), fill="#314964")
        draw.ellipse((51, y - 10, 71, y + 10), fill=color)
        text(82, y, name, label, color)
        leave, land = row["exit"][i], row["landed"][i]
        for x, ms in ((220, leave), (394, land)):
            stamp = f"{ms / 1000:.3f} s" if ms is not None else "--"
            text(x, y, stamp, number, WHITE if ms is not None else MUTED, "mm")
        elapsed = f"{land - leave} ms" if land is not None and leave is not None else "--"
        text(554, y, elapsed, number, color, "mm")
        draw.line((661, y, 893, y), fill="#3b5773", width=4)
        if leave is not None:
            a, b = track_x(leave), track_x(land if land is not None else now)
            draw.line((a, y, b, y), fill=color, width=5)
            draw.line((a, y - 10, a, y + 10), fill=color, width=3)
            draw.ellipse((b - 7, y - 7, b + 7, y + 7), outline=color, width=3,
                         fill=color if land is not None else "#14273e")
        inside = row["inside"][i]
        status = "是" if inside else "否"
        if int(row.get(f"wrong_box_{i}", 0)):
            text(984, y, f"{status}   曾错箱", label, RED, "mm")
        else:
            text(984, y, status, label, MINT if inside else MUTED, "mm")
        text(1233, y, f"{row['speed'][i]:+.1f} mm/s", number, color, "rm")

    # The separation test compares consecutive first exits in time order, regardless of colour.
    exits = sorted((ms, i) for i, ms in enumerate(row["exit"]) if ms is not None)
    text(24, 991, "相邻出锅间隔")
    for index, x in enumerate((187, 343, 499)):
        color = BALLS[exits[index][1]][1] if index < len(exits) else "#3b5773"
        draw.ellipse((x - 10, 981, x + 10, 1001), fill=color)
        if index:
            gap = exits[index][0] - exits[index - 1][0] if index < len(exits) else None
            passed = gap is not None and gap >= MIN_GAP_MS
            color = MUTED if gap is None or not row["precise"] else MINT if passed else RED
            text(x - 78, 991, "--" if gap is None else f"{gap} ms", number, color, "mm")
    text(530, 991, f"≥ {MIN_GAP_MS} ms", small, MUTED)
    text(670, 991, "双臂接触")
    text(768, 991, "是" if row["dual_grasp"] else "否", label, MINT if row["dual_grasp"] else MUTED)
    text(843, 991, "累计碰撞步数")
    text(986, 991, str(row["collision_steps"]), number, RED if row["collision_steps"] else MINT)
    text(1256, 991, "物理子步计时" if row["precise"] else "按控制步采样", label, MUTED, "rm")
    if not row["precise"]:
        text(1095, 991, "20 Hz", small, MUTED, "rm")
    return canvas


def frames(root, rows, steps, font):
    model = mj.MjModel.from_binary_path(str(root / "model.mjb"))
    data = mj.MjData(model)
    options = mj.MjvOption()
    options.geomgroup[0] = 0
    options.sitegroup[:] = 0
    cameras = (camera(172, -18, 1.05, [.032, 0, .936]), camera(90, -90, 1.10, [.018, 0, .91]))
    fonts = (ImageFont.truetype(font, 30), ImageFont.truetype(font, 21),
             ImageFont.truetype("DejaVuSansMono.ttf", 22), ImageFont.truetype("DejaVuSansMono.ttf", 17))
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
            views = []
            for view in cameras:
                renderer.update_scene(data, view, scene_option=options)
                views.append(Image.fromarray(renderer.render()))
            yield compose(views, rows[step], step, len(rows) - 1, fonts)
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
    parser.add_argument("--stride", type=int, default=1, help="每隔多少步渲染一次，播放帧率同步缩放")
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
    rows = read_rows(args.episode)
    if args.stride < 1 or preview and not 0 <= args.preview < len(rows):
        parser.error(f"Expected stride >= 1 and preview step in [0, {len(rows) - 1}]")
    steps = [args.preview] if preview else list(range(0, len(rows), args.stride))
    if not preview:
        steps[-1] = len(rows) - 1
    images = frames(args.episode, rows, steps, args.font)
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
