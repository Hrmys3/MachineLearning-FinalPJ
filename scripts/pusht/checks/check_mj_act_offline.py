"""在固定图像与机器人状态上重算 ACT，不执行任何动作。"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import h5py
import numpy as np
import yaml

from mlpj.pusht.act_data import ACT_CAMERA_NAMES, load_joint_episodes
from mlpj.pusht.mj_act_history import (ROOT, RUN, UP, HistoricalACT, digest,
                                       require, verify_history)

OFFICIAL = (0, 1, 79, 92, 93)
BASE = ROOT/"data/pusht/robodojo_demos/1127bda94f17/data/RoboDojo/push_T/arx_x5/data"


def pair_metadata(folder):
    info = json.loads((folder/"manifest.json").read_text())
    require(tuple(info["cameras"]) == ACT_CAMERA_NAMES, "相机顺序不符")
    require(info["pairs_sha256"] == digest(folder/"pairs.h5"), "配对快照核验失败")
    return dict(path=str(folder.resolve().relative_to(ROOT)), pairs_sha256=info["pairs_sha256"],
                manifest_sha256=digest(folder/"manifest.json"))


def infer_pairs(policy, folder, save, history=None):
    dev = history is not None
    n = 10 if dev else 373
    with h5py.File(folder/"pairs.h5", "r") as f:
        x = f["qpos"][:]
        require(x.shape == (n, 14), "状态维度不符")
        extra = dict(t_pose=f["t_pose"][:], pad_pose=f["pad_pose"][:])
        if dev:
            np.testing.assert_array_equal(f["layout_id"][:], np.arange(n))
            np.testing.assert_allclose(history, f["historical"][:], atol=1e-4, rtol=0)
            extra["layout_id"] = f["layout_id"][:]
        else:
            extra["target"] = f["action"][:]
            np.testing.assert_array_equal(extra["target"], f["hdf5_action"][:])
        p = np.empty((n, 8, 50, 14), np.float32)
        for t in range(n):
            isaac = f["isaac_rgb"][t]
            mujoco = f["mujoco_rgb"][t]
            for mask in range(8):
                # 位 0、1、2 分别表示头、右腕、左腕使用 MuJoCo。其他视角保留原图。
                rgb = np.stack([mujoco[j] if mask & (1 << j) else isaac[j] for j in range(3)])
                p[t, mask] = policy.predict(rgb, x[t])
            if (t+1) % 50 == 0 or t+1 == n:
                print(save.stem, t+1, "/", n, flush=True)
        if dev:
            np.testing.assert_allclose(p[:, 0], history, atol=1e-5, rtol=0)
        np.savez_compressed(save, prediction=p, qpos=x, **extra)


def train_diagnostic(policy, out):
    # 只使用已在本机的五条训练示范，不重算 train50 的统计量。
    sys.path[:0] = [str(UP.parent), str(UP)]
    from XPolicyLab.utils.process_data import decode_image_bit
    episodes = load_joint_episodes(BASE, OFFICIAL)
    for eid in OFFICIAL:
        x, y = episodes[eid]
        with h5py.File(BASE/f"episode_{eid:07d}.hdf5") as f:
            streams = [f[f"vision/{c}/colors"] for c in ACT_CAMERA_NAMES]
            pred = np.empty((len(x), 50, 14), np.float32)
            for i, q in enumerate(x):
                rgb = np.stack([decode_image_bit(stream[i]) for stream in streams])
                pred[i] = policy.predict(rgb, q)
        np.savez_compressed(out/f"train_{eid:02d}.npz", prediction=pred, qpos=x, target=y)
        print("training-pool reference", eid, len(x), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu-uuid", required=True)
    cli.add_argument("--dev-pairs", type=Path, required=True)
    cli.add_argument("--fixed-pairs", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--train-diagnostic", action="store_true")
    args = cli.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    status = dict(ok=False)
    try:
        folders = dict(dev=args.dev_pairs, fixed92=args.fixed_pairs)
        meta = {k: pair_metadata(p) for k, p in folders.items()}
        src = ROOT/"src/mlpj/pusht"
        files = (Path(__file__).resolve(), src/"mj_act_history.py", src/"act_data.py",
                 UP/"utils/process_data.py")
        (out/"sources").mkdir()
        for file in files:
            shutil.copy2(file, out/"sources"/file.name)
        frozen = yaml.safe_load((RUN/"parameters.yaml").read_text())
        train = {}
        if args.train_diagnostic:
            for i in OFFICIAL:
                train[i] = digest(BASE/f"episode_{i:07d}.hdf5")
                require(i in frozen["train_episode_ids"] and train[i] == frozen["data_sha256"][str(i)],
                        f"训练示范校验失败 {i}")
        policy = HistoricalACT(out, args.gpu_uuid)
        params = dict(**policy.meta, commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True).strip(), pairs=meta,
            source_sha256={str(p.relative_to(ROOT)): digest(p) for p in files},
            original_train_diagnostic_sha256=train, swap_bits=list(ACT_CAMERA_NAMES),
            mode="offline fixed observations, no rollout", gripper="raw before limits")
        (out/"parameters.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
        np.savez(out/"stats.npz", **policy.stats)
        history = verify_history(policy, out)
        infer_pairs(policy, args.dev_pairs, out/"dev.npz", history)
        infer_pairs(policy, args.fixed_pairs, out/"fixed92.npz")
        if args.train_diagnostic:
            train_diagnostic(policy, out)
        import torch
        status.update(ok=True, forward_calls=policy.calls,
                      peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                      files={p.name: digest(p) for p in sorted(out.glob("*.npz"))})
    except Exception:
        status["error"] = traceback.format_exc()
        raise
    finally:
        status["seconds"] = time.monotonic()-start
        (out/"status.json").write_text(json.dumps(status, indent=2))
        print("completed", status["ok"], round(status["seconds"], 1), flush=True)


if __name__ == "__main__":
    main()
