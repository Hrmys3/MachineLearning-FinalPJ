"""将 05 教师实发命令在有相机环境重跑，与无相机记录逐步核验，合成 25 Hz 视频。"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import cv2
import mujoco as mj
import numpy as np
import yaml
from PIL import Image

from mlpj.pusht.coverage import target_coverage
from mlpj.pusht.mj_cameras import CAMERAS, HEIGHT, WIDTH, WOOD, render_rgb
from mlpj.pusht.mj_env import PushTEnv, ROOT
from mlpj.pusht.mj_reference import load_reference

FPS = 25
TOL = 1e-8
HEADER = 80
SIZE = (WIDTH * len(CAMERAS), HEIGHT + HEADER)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def montage(views, index, coverage):
    """保留三路原图尺寸，在画面外写入动作序号和当前 MuJoCo 覆盖率。"""
    strip = np.full((HEADER, SIZE[0], 3), (22, 33, 44), np.uint8)

    def label(text, x, y, scale, color):
        cv2.putText(strip, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    color, 1, cv2.LINE_AA)

    white = (237, 242, 246)
    teal = (124, 226, 212)
    label("MuJoCo    /    Push-T    /    Layout 05    /    Teacher commands", 18, 30, .7, white)
    label(f"Frame {index:03d}     /     {index/FPS:.2f} s", 656, 30, .7, white)
    label(f"Coverage   {coverage:.2%}", 1296, 30, .7, white)
    for i, text in enumerate(("HEAD", "RIGHT WRIST", "LEFT WRIST")):
        label(text, i * WIDTH + 18, 64, .55, teal)
    return np.vstack((strip, np.hstack([views[k] for k in CAMERAS])))


def encode(path):
    return subprocess.Popen([
        "ffmpeg", "-nostdin", "-loglevel", "error", "-n", "-f", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{SIZE[0]}x{SIZE[1]}", "-framerate", str(FPS),
        "-i", "pipe:0", "-an", "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p",
        "-preset", "veryfast", "-crf", "17", "-movflags", "+faststart", str(path)
    ], stdin=subprocess.PIPE)


def verify_video(path, count):
    probe = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=codec_name,width,height,nb_read_frames,avg_frame_rate,duration",
        "-of", "json", str(path)
    ])
    stream = json.loads(probe)["streams"][0]
    if (stream["codec_name"] != "h264" or (stream["width"], stream["height"]) != SIZE
            or stream["avg_frame_rate"] != f"{FPS}/1" or int(stream["nb_read_frames"]) != count):
        raise ValueError(f"视频帧数或编码不符 {stream}")
    return dict(**stream, sha256=digest(path))


def replay(source, output, limit):
    ref = load_reference("05")
    params = source / "parameters.yaml"
    settings = yaml.safe_load(params.read_text())["settings"]["calibrated"]
    path = source / "calibrated/05/states.npz"
    with np.load(path, allow_pickle=False) as states:
        if not np.array_equal(states["actions"], ref.actions):
            raise ValueError("无相机记录与教师实发命令不一致")
        expected = states["qpos"]
    total = len(ref.actions)
    count = total if limit is None else limit
    if not 1 <= count <= total:
        raise ValueError(f"需要 1 到 {total} 步")
    if expected.shape != (total + 1, 23) or not np.isfinite(expected).all():
        raise ValueError("无相机 qpos 维度或数值异常")

    output.mkdir(parents=True)
    src = ROOT / "src/mlpj/pusht"
    files = [Path(__file__).resolve(), *(src / name for name in
             ("mj_env.py", "mj_reference.py", "mj_cameras.py", "coverage.py")), ROOT / WOOD]
    metadata = dict(mode="calibrated open loop with cameras", policy=None, seed=None,
                    replay=str(source), parameters_sha256=digest(params), states_sha256=digest(path),
                    teacher=ref.metadata, settings=settings, source_steps=total,
                    prefix_only=count < total, cameras=CAMERAS, input="640x480 RGB uint8",
                    alignment="frame 1 is after action 1, t=0.04 s", qpos_abs_limit=TOL,
                    git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    versions=dict(mujoco=mj.__version__, numpy=np.__version__, cv2=cv2.__version__,
                                  mujoco_gl=os.environ.get("MUJOCO_GL")),
                    source_sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in files})
    (output / "parameters.json").write_text(json.dumps(metadata, indent=2, allow_nan=False))
    env = PushTEnv(5, cameras=True, settings=settings)
    env.reset(ref.q[0], ref.t[0], ref.pad[0])
    # 原轨迹仅用于比对，不写回 qpos。画面中的覆盖率按当前仿真状态计算。
    initial_error = float(np.max(np.abs(env.data.qpos - expected[0])))
    if not initial_error < TOL:
        raise ValueError(f"初态不符 {initial_error}")
    video = output / "replay.mp4"
    errors = [initial_error]
    coverages = []
    keyframes = {1, 156, count}
    peak_frame = None
    peak = -1.
    with (output / "steps.csv").open("x", newline="") as stream, \
            mj.Renderer(env.model, height=HEIGHT, width=WIDTH) as renderer, encode(video) as encoder:
        writer = csv.writer(stream)
        writer.writerow(["frame_after_action", "time_s", "coverage", "max_abs_qpos_error"])
        for i, command in enumerate(ref.actions[:count], 1):
            qpos = env.step(command, monitor=True)
            error = float(np.max(np.abs(qpos - expected[i])))
            coverage = float(target_coverage(qpos[16:], env.pad))
            errors.append(error)
            coverages.append(coverage)
            writer.writerow([i, env.data.time, coverage, error])
            if not error < TOL or abs(env.data.time - i / FPS) > 1e-7:
                raise ValueError(f"第 {i} 步不符 max_abs_qpos_error={error}, time={env.data.time}")
            image = montage(render_rgb(renderer, env.data), i, coverage)
            encoder.stdin.write(image.tobytes())
            if env.first_contact:
                keyframes.add(env.first_contact[0])
            if i in keyframes:
                Image.fromarray(image).save(output / f"frame_{i:03d}.png")
            if coverage > peak:
                peak, peak_frame, peak_index = coverage, image, i
    if encoder.returncode:
        raise RuntimeError("视频编码失败")
    Image.fromarray(peak_frame).save(output / f"frame_{peak_index:03d}.png")
    keyframes.add(peak_index)
    summary = dict(frames=count, full_replay=count == total, qpos_compared=count + 1,
                   max_abs_qpos_error=max(errors), max_error_action=int(np.argmax(errors)),
                   qpos_abs_limit=TOL, first_contact=env.first_contact, peak_action=peak_index,
                   coverage_peak=peak, coverage_final=coverages[-1],
                   keyframes=sorted(k for k in keyframes if k <= count),
                   video=verify_video(video, count))
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True, help="无相机回放结果根目录")
    parser.add_argument("--output", type=Path, required=True, help="新建的独立视频目录")
    parser.add_argument("--limit", type=int, help="仅做指定步数的前缀检查，默认完整回放")
    args = parser.parse_args()
    if not all(shutil.which(name) for name in ("ffmpeg", "ffprobe")):
        parser.error("需要 ffmpeg 和 ffprobe")
    replay(args.replay, args.output, args.limit)
