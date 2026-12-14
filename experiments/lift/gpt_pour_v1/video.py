"""用 model.mjb、states.jsonl 和 steps.csv 离线重绘双臂倾倒，不推进仿真。"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import mujoco as mj
from PIL import Image, ImageDraw, ImageFont


FPS, VIEW = 20, 400
SIZE = (1280, 976)
WHITE, MUTED, GOLD, MINT, BLUE, RED = (
    "#ecf4ff", "#a2bbd3", "#ffd078", "#6ce7c7", "#83cfff", "#ff8c8d"
)


def read_rows(root):
    with (root / "steps.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Empty steps.csv")
    collisions = 0
    for step, row in enumerate(rows):
        if int(row["step"]) != step:
            raise ValueError(f"Missing or out-of-order CSV step {step}")
        for name in ("step", "landed", "in_bin", "in_pot", "a_grasp", "b_grasp", "collision"):
            row[name] = int(row[name])
        for name in ("tilt_deg", "pot_x_mm", "pot_z_mm", "receiver_y_mm", "receiver_v_mm_s"):
            row[name] = float(row[name])
        collisions += row["collision"]
        row["collision_steps"] = collisions
    return rows


def camera(azimuth, elevation, distance, focus):
    view = mj.MjvCamera()
    mj.mjv_defaultCamera(view)
    view.azimuth, view.elevation, view.distance = azimuth, elevation, distance
    view.lookat[:] = focus
    return view


def compose(views, rows, step, fonts):
    title, label, number, small, large = fonts
    row, last = rows[step], len(rows) - 1
    canvas = Image.new("RGB", SIZE, "#0b1829")
    draw = ImageDraw.Draw(canvas)

    def text(x, y, value, font=label, color=WHITE, anchor="lm"):
        draw.text((x, y), value, anchor=anchor, font=font, fill=color)

    text(24, 35, "LEVEL 07", number, MINT)
    text(172, 34, "双臂倾倒", title)
    text(322, 35, "移动接球", label, MUTED)
    text(1256, 34, f"Step {step:03d} / {last}    {step / FPS:.2f} s", number, MINT, "rm")
    draw.line((24, 63, 1256, 63), fill="#304760", width=3)
    draw.line((24, 63, 24 + 1232 * step // max(1, last), 63), fill=MINT, width=3)
    text(24, 89, "斜视   锅体位置")
    text(628, 89, f"X {row['pot_x_mm']:+.0f}   Z {row['pot_z_mm']:.0f} mm", number, GOLD, "rm")
    text(652, 89, "俯视   接收器位置")
    text(1256, 89, f"Y {row['receiver_y_mm']:+.1f} mm", number, MINT, "rm")
    for x, image in zip((24, 652), views):
        canvas.paste(image.resize((604, 604), Image.Resampling.LANCZOS), (x, 112))
    for left, right in ((24, 407), (421, 859), (873, 1256)):
        draw.rounded_rectangle((left, 732, right, 958), radius=16, fill="#14273e")

    text(46, 766, "锅体倾角")
    text(385, 766, f"{row['tilt_deg']:.1f}°", large, GOLD, "rm")
    for angle in (0, 90, 180):
        y = 895 - angle // 2
        text(89, y, f"{angle}°", small, MUTED, "rm")
        draw.line((99, y, 384, y), fill="#3c5874", width=2)
    points = [(99 + 285 * i // max(1, last), 895 - round(r["tilt_deg"] / 2))
              for i, r in enumerate(rows[:step + 1])]
    if step:
        draw.line(points, fill=GOLD, width=3)
    x, y = points[-1]
    draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=GOLD)
    contact = ("两臂均无", "仅零号臂", "仅一号臂", "两臂均有")
    index = row["a_grasp"] + 2 * row["b_grasp"]
    text(46, 930, "双指接触")
    text(385, 930, contact[index], label, MINT if index == 3 else MUTED, "rm")

    for i, (name, key, color) in enumerate((("当前锅内", "in_pot", GOLD),
                                           ("当前箱内", "in_bin", BLUE),
                                           ("移动中有效落底", "landed", MINT))):
        count, y = row[key], 765 + i * 51
        text(445, y, name)
        for j in range(3):
            x = 651 + j * 31
            draw.ellipse((x - 10, y - 10, x + 10, y + 10), fill=color if j < count else "#36526f")
        text(835, y, f"{count} / 3", number, color, "rm")
    draw.line((445, 895, 835, 895), fill="#36526f")
    if "retain_s" in row:
        retain = float(row["retain_s"])
        text(445, 927, "三球连续留箱")
        text(835, 927, f"{retain:.2f} / 2 s", number, MINT if retain >= 2 else MUTED, "rm")

    text(895, 766, "接收器速度")
    speed = row["receiver_v_mm_s"]
    text(1234, 766, f"{speed:+.1f} mm/s", number, MINT if abs(speed) >= 50 else MUTED, "rm")
    # The rail is labelled in world Y. Positive velocity moves towards +Y.
    draw.line((906, 827, 1222, 827), fill="#47647e", width=5)
    for x, value in ((906, "-240"), (1064, "0"), (1222, "+240")):
        draw.line((x, 816, x, 838), fill=MUTED, width=2)
        text(x, 861, value, small, MUTED, "mm")
    x = 1064 + round(158 * max(-1, min(1, row["receiver_y_mm"] / 240)))
    draw.rounded_rectangle((x - 15, 812, x + 15, 842), radius=7, fill=MINT)
    if abs(speed) >= 0.1:
        sign = 1 if speed > 0 else -1
        draw.polygon([(x + sign * 8, 827), (x - sign * 5, 819), (x - sign * 5, 835)], fill="#14273e")
    draw.line((895, 895, 1234, 895), fill="#36526f")
    text(895, 927, "累计碰撞步数")
    text(1234, 927, str(row["collision_steps"]), number, RED if row["collision_steps"] else MINT, "rm")
    return canvas


def frames(root, rows, steps, font):
    model = mj.MjModel.from_binary_path(str(root / "model.mjb"))
    data = mj.MjData(model)
    options = mj.MjvOption()
    options.geomgroup[0] = 0
    options.sitegroup[:] = 0
    cameras = (camera(172, -18, 1.05, [.032, 0, .936]), camera(90, -90, 1., [.018, 0, .91]))
    fonts = (ImageFont.truetype(font, 30), ImageFont.truetype(font, 21),
             ImageFont.truetype("DejaVuSansMono.ttf", 23), ImageFont.truetype("DejaVuSansMono.ttf", 16),
             ImageFont.truetype("DejaVuSansMono-Bold.ttf", 29))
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
            yield compose(views, rows, step, fonts)
            if step == steps[-1]:
                return
    raise ValueError("Missing final state in states.jsonl")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path, help="实验记录目录")
    parser.add_argument("--stride", type=int, default=1, help="每隔多少步渲染一次，播放帧率同步缩放")
    parser.add_argument("--preview", type=int, metavar="STEP", help="只输出指定步骤的 PNG")
    parser.add_argument("--output", type=Path, help="指定新文件，默认写入实验目录")
    parser.add_argument("--font", default="DroidSansFallbackFull.ttf", help="中文字体")
    args = parser.parse_args()
    preview = args.preview is not None
    output = args.output or args.episode / (f"preview_{args.preview:04d}.png" if preview else "replay.mp4")
    if output.suffix.lower() != (".png" if preview else ".mp4"):
        parser.error("Expected a .png preview or .mp4 replay path")
    if output.exists():
        raise FileExistsError(output)
    rows = read_rows(args.episode)
    if args.stride < 1 or preview and not 0 <= args.preview < len(rows):
        parser.error(f"Expected stride >= 1 and preview step in [0, {len(rows) - 1}]")
    steps = [args.preview] if preview else list(range(0, len(rows), args.stride))
    if not preview:
        # Show the terminal score even when the last block is shorter than one stride.
        steps[-1] = len(rows) - 1
    images = frames(args.episode, rows, steps, args.font)
    with TemporaryDirectory(dir=output.parent) as temporary:
        path = Path(temporary) / ("frame.png" if preview else "video.mp4")
        if preview:
            for image in images:
                image.save(path)
        else:
            command = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                       "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", f"{FPS}/{args.stride}", "-i", "-",
                       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
            with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
                for image in images:
                    encoder.stdin.write(image.tobytes())
            if encoder.returncode:
                raise subprocess.CalledProcessError(encoder.returncode, command)
        output.hardlink_to(path)
    print(output)


if __name__ == "__main__":
    main()
