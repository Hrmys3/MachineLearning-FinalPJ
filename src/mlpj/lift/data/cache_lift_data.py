"""将选定 Lift 示范转换为逐轨迹 HDF5；保留原始 RGB 分辨率。"""

import argparse
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import pyarrow.parquet as pq

from mlpj.common import paths

CAMERAS = ("agentview", "robot0_eye_in_hand")


def load_rows(root: Path, selected: set[int]) -> tuple[dict, dict]:
    """示范可跨 Parquet 分片，先按全局编号归集帧。"""
    metadata = {}
    for path in sorted((root / "meta/episodes").rglob("*.parquet")):
        for row in pq.read_table(path).to_pylist():
            metadata[row["episode_index"]] = row

    frame_rows = {}
    for path in sorted((root / "data").rglob("*.parquet")):
        for row in pq.read_table(path).to_pylist():
            if row["episode_index"] in selected:
                frame_rows.setdefault(row["episode_index"], []).append(row)
    return metadata, frame_rows


def check_file(path: Path, episode_id: int, rows: list[dict]) -> None:
    length = len(rows)
    with h5py.File(path, "r") as f:
        assert f.attrs["episode_index"] == episode_id
        assert f["state"].shape == (length, 9)
        assert f["action"].shape == (length, 7)
        assert np.isfinite(f["state"][:]).all()
        assert np.isfinite(f["action"][:]).all()
        for name, column in (("state", "observation.state"), ("action", "action")):
            if not np.array_equal(f[name][:], np.asarray([r[column] for r in rows], dtype=np.float32)):
                raise ValueError(f"{path} 的 {name} 与示范不一致，不自动覆盖")
        for camera in CAMERAS:
            images = f[f"images/{camera}"]
            assert images.shape == (length, 256, 256, 3)
            assert images.dtype == np.uint8
            # 实际读取全部图像，检查压缩数据是否可解码。
            for image in images:
                assert image.shape == (256, 256, 3)


def write_camera(
    f: h5py.File, root: Path, info: dict, meta: dict, camera: str,
) -> None:
    """按视频起始时间定位，逐帧将 BGR 转为 RGB，保留原图朝向。"""
    episode_id = meta["episode_index"]
    length = meta["length"]
    key = f"observation.images.{camera}"
    prefix = f"videos/{key}"
    video_path = root / info["video_path"].format(
        video_key=key,
        chunk_index=meta[f"{prefix}/chunk_index"],
        file_index=meta[f"{prefix}/file_index"],
    )

    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        assert abs(fps - info["fps"]) < 0.01
        first = round(meta[f"{prefix}/from_timestamp"] * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        actual = cap.get(cv2.CAP_PROP_POS_FRAMES)
        assert abs(actual - first) < 0.5, (actual, first)

        dataset = f.create_dataset(
            f"images/{camera}",
            shape=(length, 256, 256, 3),
            dtype=np.uint8,
            chunks=(1, 256, 256, 3),
            compression="gzip",
            compression_opts=1,
        )
        for t in range(length):
            ok, bgr = cap.read()
            if not ok:
                raise RuntimeError(
                    f"Video ended: episode={episode_id}, frame={t}"
                )
            dataset[t] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def cache_episode(root: Path, output: Path, info: dict, meta: dict, rows: list[dict]) -> None:
    """已有缓存只校验，新缓存通过完整读取检查后再改名。"""
    episode_id = meta["episode_index"]
    rows = sorted(rows, key=lambda row: row["frame_index"])
    length = len(rows)

    assert length == meta["length"]
    assert [r["frame_index"] for r in rows] == list(range(length))
    assert all(r["task_index"] == 0 for r in rows)

    destination = output / f"episode_{episode_id:04d}.hdf5"
    if destination.exists():
        check_file(destination, episode_id, rows)
        print("Verified existing:", destination.name, flush=True)
        return

    temporary = destination.with_suffix(".tmp")

    with h5py.File(temporary, "x") as f:
        f.attrs["episode_index"] = episode_id
        f.attrs["fps"] = info["fps"]
        f.attrs["image_format"] = "RGB; no extra vertical flip"
        f.attrs["state_fields"] = "eef_pos,eef_quat_xyzw,gripper_qpos"

        f.create_dataset(
            "state",
            data=np.asarray(
                [r["observation.state"] for r in rows],
                dtype=np.float32,
            ),
        )
        f.create_dataset(
            "action",
            data=np.asarray([r["action"] for r in rows], dtype=np.float32),
        )

        for camera in CAMERAS:
            write_camera(f, root, info, meta, camera)

    check_file(temporary, episode_id, rows)
    temporary.replace(destination)
    print(f"Saved: {destination.name}, frames={length}", flush=True)


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    root = paths.PROJECT_ROOT / "data/lift/robomimic_mt4_ph"
    output = paths.PROJECT_ROOT / "data/lift/lift_act/episodes"
    output.mkdir(parents=True, exist_ok=True)
    info = json.loads((root / "meta/info.json").read_text())
    splits = json.loads((output.parent / "splits.json").read_text())
    selected = set(splits["train_50"] + splits["valid"])
    metadata, frame_rows = load_rows(root, selected)
    for episode_id in sorted(selected):
        cache_episode(root, output, info, metadata[episode_id], frame_rows[episode_id])
    print(f"PASS: {len(selected)} selected episodes cached and verified.")


if __name__ == "__main__":
    main()
