"""Offline torque diagnostic, without the moving-target task's outcome in the control loop."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from scene import H, create


def check(source, root):
    root.mkdir(parents=True, exist_ok=False)
    prefix = source.read_bytes()
    actions = [row for line in prefix.splitlines()[:15] for row in json.loads(line)["actions"]]
    assert len(actions) == 75
    for dx, dz, pitch, n in [(.38,.44,.12,5),(.35,.26,.35,5),(.23,.145,.41,20),(.1,.105,.45,10)]:
        actions.extend([[dx,.05,dz,0,pitch,0,1, dx,-.05,dz,0,pitch,0,1]]*n)
    (root / "actions.json").write_text(json.dumps(dict(prefix_sha256=hashlib.sha256(prefix).hexdigest(),
                                                       actions=actions)))
    (root / "scene.py").write_bytes(Path(__file__).with_name("scene.py").read_bytes())
    env = create()
    try:
        env.reset()
        rows = []
        states = []
        for step, a in enumerate(actions, 1):
            obs, _, _, _ = env.step(np.asarray(a, float))
            sim = env.sim
            mat = sim.data.body_xmat[env.pot_body_id].reshape(3, 3)
            row = dict(step=step, pot_pitch=np.degrees(np.arctan2(mat[0,2], mat[2,2])))
            for i in range(2):
                rot = Rotation.from_quat(obs[f"robot{i}_eef_quat"]).as_matrix()
                row[f"arm{i}_pitch"] = np.degrees(np.arctan2(-rot[0,2], -rot[2,2]))
                for k,v in zip("xyz", obs[f"robot{i}_eef_pos"]):
                    row[f"arm{i}_{k}"] = 1000*v
                row[f"arm{i}_gap"] = 1000*np.abs(obs[f"robot{i}_gripper_qpos"]).sum()
            rows.append(row)
            states.append(sim.get_state().flatten())
        with (root / "angles.csv").open("x",newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        np.save(root / "states.npy",states)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    check(args.source, args.output)
