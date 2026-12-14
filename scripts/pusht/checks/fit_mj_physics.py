"""以 05 的关节实测与教师轨迹标定。禁止用其他布局选参。"""
import argparse
import csv
import hashlib
import itertools
import json
import multiprocessing as mp
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np
import yaml

from mlpj.pusht.mj_env import ARMS, CONFIG, FINGERS, PushTEnv
from mlpj.pusht.mj_reference import load_reference


def table(path, rows):
    with path.open("x", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def fit_drive(path, base):
    ref = load_reference("first05")  # 双指实测，仅 05 右臂在动
    env = PushTEnv(settings=base)
    rows = []
    for arm, jaw in itertools.product([40, 47, 48, 49, 49.5, 50, 51, 57.6],
                                      [100, 103, 104, 104.5, 105, 105.5, 106, 109.2]):
        env.model.actuator_biasprm[ARMS, 2] = -arm
        env.model.actuator_biasprm[FINGERS, 2] = -jaw
        env.reset(ref.q[0], ref.t[0], ref.pad[0])
        simulated = np.stack([env.step(u, monitor=True) for u in ref.actions[:78]])
        if env.first_contact is not None:
            raise ValueError("标定前段出现接触")
        err = simulated[:, :16] - ref.q[1:79]
        arm_err = np.mean(err[:, 8:14] ** 2) ** .5 * 1000
        jaw_err = np.mean(err[:, 14:16] ** 2) ** .5 * 1000
        rows.append(dict(arm_kv=arm, jaw_kv=jaw, arm_mrad=arm_err, jaw_mm=jaw_err,
                         cost=arm_err + 10 * jaw_err))
    rows.sort(key=lambda x: x["cost"])
    table(path / "drive.csv", rows)
    return {k: rows[0][k] for k in ("arm_kv", "jaw_kv")}


def init_worker(settings):
    global env, ref
    env = PushTEnv(settings=settings)
    ref = load_reference("05")


def contact_trial(values):
    cone, ratio, table_mu, tip_mu, tc = values
    opt = dict(cone=cone, impratio=ratio, table_mu=table_mu, tip_mu=tip_mu, contact_time=tc)
    m = env.model
    m.opt.cone = int(cone == "elliptic")
    m.opt.impratio = ratio
    m.geom_friction[m.geom_contype == 1, 0] = table_mu
    m.geom_friction[m.geom_contype == 2, 0] = tip_mu
    m.geom_solref[m.geom_contype != 0, 0] = tc
    env.reset(ref.q[0], ref.t[0], ref.pad[0])
    try:
        sim = np.stack([env.step(u)[16:] for u in ref.actions])
    except RuntimeError:
        return dict(**opt, cost=float("inf"), xy_mean_mm=None, angle_mean_deg=None,
                    xy_first_mm=None, xy_final_mm=None, max_lift_mm=None)
    true = ref.t[1:]
    xy = 1000 * np.linalg.norm(sim[:, :2] - true[:, :2], axis=1)
    dot = np.sum(sim[:, 3:] * true[:, 3:], axis=1)
    ang = 2 * np.arccos(np.clip(abs(dot) / np.linalg.norm(true[:, 3:], axis=1), 0., 1.))
    lift = 1000 * (sim[:, 2].max() - ref.t[0, 2])
    # 平移 + 40 mm 特征半径上的旋转弧长。4 次推动分段等权，避免只追求终点。
    err = xy + 40 * ang
    cuts = (78, 156, 254, 357, 460)
    score = np.mean([np.mean(err[i:j]) for i, j in zip(cuts, cuts[1:])])
    return dict(**opt, cost=float(score) if lift <= 10 else float("inf"),
                xy_mean_mm=float(xy[78:].mean()), angle_mean_deg=float(np.degrees(ang[78:]).mean()),
                xy_first_mm=float(xy[155]), xy_final_mm=float(xy[-1]), max_lift_mm=float(lift))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--refine", action="store_true", help="在布局 05 的两组粗搜候选附近细化接触参数")
    args = parser.parse_args()
    path = args.output
    path.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__), Path(__file__).parents[3]/"src/mlpj/pusht/mj_env.py",
               Path(__file__).parents[3]/"src/mlpj/pusht/mj_reference.py", CONFIG]
    manifest = dict(commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    mujoco=mj.__version__, numpy=np.__version__, workers=args.workers, refine=args.refine,
                    sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                    data=[load_reference(k).metadata for k in ("05", "first05")])
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2))
    for p in sources:
        (path / p.name).write_bytes(p.read_bytes())
    settings = yaml.safe_load(CONFIG.read_text())["base"]
    settings.update(fit_drive(path, settings))
    print("drive", settings, flush=True)
    grid = [(cone, ratio, tab, tip, tc)
            for cone, ratio in (("pyramidal", 1), ("elliptic", 1), ("elliptic", 10), ("elliptic", 50))
            for tab, tip, tc in itertools.product((.3, .45, .6, .8, 1.),
                                                  (.6, 1., 1.4, 1.8, 2., 2.4),
                                                  (.008, .012, .02))]
    if args.refine:
        # 仅根据 05 的粗搜结果设置两块局部网格，保留各自中心点。
        grid = list(itertools.product(("elliptic",), (25, 50, 75),
                                      (.5, .55, .6, .65, .7), (.8, .9, 1., 1.1, 1.2),
                                      (.010, .012, .014)))
        grid += list(itertools.product(("elliptic",), (1, 2),
                                       (.7, .75, .8, .85, .9), (1.2, 1.3, 1.4, 1.5, 1.6),
                                       (.018, .020, .022)))
    rows = []
    with mp.get_context("spawn").Pool(args.workers, init_worker, (settings,)) as pool:
        for row in pool.imap(contact_trial, grid, chunksize=3):
            rows.append(row)
            if len(rows) % 90 == 0:
                print("completed", len(rows), "of", len(grid), min(rows, key=lambda x:x["cost"]), flush=True)
    rows.sort(key=lambda x: x["cost"])
    table(path / "contact.csv", rows)
    if not np.isfinite(rows[0]["cost"]):
        raise RuntimeError("没有可用参数")
    for k in ("cone", "impratio", "table_mu", "tip_mu", "contact_time"):
        settings[k] = rows[0][k]
    (path / "fitted.yaml").write_text(yaml.safe_dump(settings))
    print(settings)


if __name__ == "__main__":
    main()
