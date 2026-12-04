"""Replay train50 demonstration joint targets on development layout 0."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from check_act_eval_link import ROOT, main


class DemoReplay:
    def __init__(self, path):
        self.path = path
        with path.open("rb") as stream:
            self.sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        with h5py.File(path) as f:
            if f["additional_info/frequency"][()] != 25:
                raise ValueError("expected 25 Hz")
            self.actions = {}
            for arm in ("left", "right"):
                for field, dim in (("arm_joint_state", 6), ("ee_joint_state", 1)):
                    key = f"{arm}_{field}"
                    values = f[f"action/{key}s"][:]
                    if values.ndim != 2 or values.shape[1] != dim or not np.isfinite(values).all():
                        raise ValueError(key)
                    self.actions[key] = values
        lengths = {len(values) for values in self.actions.values()}
        if len(lengths) != 1 or min(lengths) < 1:
            raise ValueError("inconsistent action lengths")
        self.length = lengths.pop()
        self.index = 0

    def call(self, func_name, **kwargs):
        if func_name == "reset":
            self.index = 0
        elif func_name == "get_action":
            action = {k: v[self.index].tolist() for k, v in self.actions.items()}
            self.index += 1
            return [action]
        elif func_name != "update_obs":
            raise ValueError(func_name)

    def close(self):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--gpu-uuid")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    split = json.loads((ROOT / "configs/pusht/splits_v1.json").read_text())
    if args.episode not in split["train50"]:
        parser.error("only train50 episodes are eligible")
    replay = DemoReplay(args.data_dir / f"episode_{args.episode:07d}.hdf5")
    args.steps = min(600, replay.length)
    if args.check_only:
        replay.call("reset")
        for _ in range(args.steps):
            replay.call("get_action")
        print(replay.path.name, replay.index, replay.sha256)
    else:
        if not args.output or not args.gpu_uuid:
            parser.error("simulation requires --output and --gpu-uuid")
        args.demo_replay = replay
        args.layout_id, args.port = 0, 1
        args.isolate_cuda = args.evaluation = True
        args.max_existing_gpu_mib, args.max_existing_gpu_utilization = 1536, 100
        raise SystemExit(main(args))
