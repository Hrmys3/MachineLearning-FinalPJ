"""检查社区数据与官方源动作的一致性，并导出首条示范预览。"""

import argparse
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from mlpj.common import paths


def load_episode(root: Path, info: dict, episode_id: int) -> tuple[dict, np.ndarray]:
    """按示范编号查找视频及帧表，核对 PH 末端状态与动作维度。"""
    metadata = []
    for path in sorted((root / "meta/episodes").rglob("*.parquet")):
        metadata.extend(pq.read_table(path).to_pylist())

    episode = next(
        row for row in metadata if row["episode_index"] == episode_id
    )

    data_path = root / info["data_path"].format(
        chunk_index=episode["data/chunk_index"],
        file_index=episode["data/file_index"],
    )
    rows = [
        row for row in pq.read_table(data_path).to_pylist()
        if row["episode_index"] == episode_id
    ]
    rows.sort(key=lambda row: row["frame_index"])

    assert len(rows) == episode["length"]
    assert [r["frame_index"] for r in rows] == list(range(len(rows)))
    assert all(r["task_index"] == 0 for r in rows)

    states = np.asarray([r["observation.state"] for r in rows])
    actions = np.asarray([r["action"] for r in rows])
    assert states.shape == (len(rows), 9)
    assert actions.shape == (len(rows), 7)
    assert np.isfinite(states).all() and np.isfinite(actions).all()
    return episode, actions


def check_actions(root: Path, source: Path, episode_id: int, actions: np.ndarray) -> None:
    """通过来源映射定位官方示范，逐帧检查动作是否对齐。"""
    mapping = [
        json.loads(line)
        for line in (root / "meta/robomimic_source_episodes.jsonl")
        .read_text().splitlines()
        if line.strip()
    ]
    source_row = next(r for r in mapping if r["episode_index"] == episode_id)

    with h5py.File(source, "r") as f:
        original = f["data"][source_row["source_demo_key"]]["actions"][:]

    assert original.shape == actions.shape
    difference = float(np.max(np.abs(original - actions)))
    print("Episode:", episode_id, "frames:", len(actions))
    print("Maximum action difference from official source:", difference)
    assert np.allclose(original, actions, atol=1e-6, rtol=0)


def save_preview(root: Path, output: Path, info: dict, episode: dict, camera: str) -> None:
    episode_id = episode["episode_index"]
    key = f"observation.images.{camera}"
    prefix = f"videos/{key}"
    video_path = root / info["video_path"].format(
        video_key=key,
        chunk_index=episode[f"{prefix}/chunk_index"],
        file_index=episode[f"{prefix}/file_index"],
    )
    start_time = episode[f"{prefix}/from_timestamp"]

    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        assert abs(fps - info["fps"]) < 0.01, fps
        start_frame = round(start_time * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        frames = []
        for _ in range(episode["length"]):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Video ended before episode was decoded.")
            # OpenCV 返回 BGR；数据集视频先不额外上下翻转。
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(rgb))
    finally:
        cap.release()

    frames[0].save(output / f"episode_{episode_id}_{camera}_first.png")
    frames[-1].save(output / f"episode_{episode_id}_{camera}_last.png")
    frames[0].save(
        output / f"episode_{episode_id}_{camera}.gif",
        save_all=True,
        append_images=frames[1:],
        duration=50,
        loop=0,
    )
    print(camera, "decoded frames:", len(frames), "start frame:", start_frame)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/lift/dataset_check"),
        help="用于保存图像预览的新目录",
    )
    output = paths.PROJECT_ROOT / parser.parse_args().output
    if output.exists():
        raise FileExistsError(f"{output} 已存在，请用 --output 选择新目录")

    root = paths.PROJECT_ROOT / "data/lift/robomimic_mt4_ph"
    source = paths.PROJECT_ROOT / "data/lift/robomimic_source/v1.5/lift/ph/demo_v15.hdf5"
    info = json.loads((root / "meta/info.json").read_text())
    episode_id = 0
    episode, actions = load_episode(root, info, episode_id)
    check_actions(root, source, episode_id, actions)

    output.mkdir(parents=True, exist_ok=False)
    for camera in ("agentview", "robot0_eye_in_hand"):
        save_preview(root, output, info, episode, camera)
    print("PASS: action consistency and video decoding checks completed.")
    print("Preview directory:", output.resolve())


if __name__ == "__main__":
    main()
