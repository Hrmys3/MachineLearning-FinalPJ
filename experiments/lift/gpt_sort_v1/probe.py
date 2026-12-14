"""Unscored development diagnostic. Log actual dynamics, never control from them."""
import argparse
import csv
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

from motion import plan, REFERENCE
from scene import create, SEED


def probe(out, n, uniform):
    actions = plan()[:n]
    out.mkdir(parents=True, exist_ok=False)
    for src in ("motion.py", "scene.py", "probe.py"):
        shutil.copyfile(Path(__file__).with_name(src), out / src)
    shutil.copyfile(REFERENCE, out / REFERENCE.name)
    meta = dict(uniform=uniform, seed=SEED, steps=len(actions), actions=actions.tolist(),
                commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    (out / "plan.json").write_text(json.dumps(meta))
    env = create(uniform)
    try:
        env.reset()
        sim = env.sim
        marbles = [sim.model.body_name2id(f"marble{i}") for i in range(3)]
        bins = [sim.model.body_name2id(f"receiver{i}") for i in range(3)]
        with (out / "diagnostic.csv").open("x") as stream:
            writer = csv.writer(stream)
            writer.writerow(["step","tilt","x","y","z",*[f"{k}{i}" for i in range(3)
                           for k in ("local","x","y","z","bin_y")],"contacts"])
            for step, action in enumerate(actions, 1):
                env.step(action)
                d = sim.data
                p = d.body_xpos[env.pot_body_id]
                rot = d.body_xmat[env.pot_body_id].reshape(3, 3)
                a = np.degrees(np.arctan2(rot[0, 2], rot[2, 2]))
                vals = []
                for m,b in zip(marbles,bins):
                    v=d.body_xpos[m]
                    vals.extend([((v-p)@rot)[2],*v,d.body_xpos[b,1]])
                pairs = []
                for c in d.contact[:d.ncon]:
                    x,y = [sim.model.geom_id2name(g) or "" for g in (c.geom1,c.geom2)]
                    if 'receiver' in x+y or ('marble' in x+y and 'table' in x+y):
                        pairs.append(x+"/"+y)
                writer.writerow([step,round(a,3),*np.round(np.r_[p,vals]*1000,2)," ".join(pairs)])
                if step%5==0:
                    stream.flush()
    finally:
        env.close()


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=230)
    parser.add_argument("--uniform", action="store_true")
    args=parser.parse_args()
    probe(args.output, args.steps, args.uniform)
