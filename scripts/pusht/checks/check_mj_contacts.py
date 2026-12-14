"""冻结配置的接触诊断。05 还可选择刚度敏感性检查，不修改模型配置。"""
import argparse
import csv
from functools import lru_cache
import hashlib
import itertools
import json
import multiprocessing as mp
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
import yaml

from mlpj.pusht.mj_env import CONFIG, PushTEnv
from mlpj.pusht.mj_reference import load_reference


@lru_cache(maxsize=4)
def setup(case):
    ref = load_reference(case)
    cfg = yaml.safe_load(CONFIG.read_text())["calibrated"]
    env = PushTEnv(settings=cfg)
    return ref, env


def check(case, values=None, log=None):
    ref, env = setup(case)
    m = env.model
    robot = m.geom_contype == 2
    table = m.geom_contype == 1
    if values is not None:
        stiffness, damping, table_mu, tip_mu = values
        m.geom_solref[robot] = [-stiffness, -damping]
        m.geom_friction[table, 0] = table_mu
        m.geom_friction[robot, 0] = tip_mu
    mstep = mj.mj_step
    depths = np.zeros((len(ref.actions)*10, 2))
    pair = np.zeros((m.ngeom, m.ngeom), int)
    for a in env.t_geoms:
        for b in env.arm_geoms:
            pair[a, b] = pair[b, a] = 1
        desk = m.geom("table").id
        pair[a, desk] = pair[desk, a] = 2

    def record(model, data):
        mstep(model, data)
        i = round(data.time/.004)-1
        # 接触来自该子步求解，位置取该子步的积分末态。
        contact = data.contact
        geom = contact.geom
        types = pair[geom[:, 0], geom[:, 1]]
        for k, (kind, dist) in enumerate(zip(types, contact.dist)):
            if not kind:
                continue
            depths[i, kind-1] = max(depths[i, kind-1], -dist*1000)
            if log is not None and kind == 1:
                force = np.empty(6)
                mj.mj_contactForce(m, data, k, force)
                log.writerow([i+1, i//10+1, m.geom(geom[k, 0]).name, m.geom(geom[k, 1]).name,
                              dist*1000, force[0], (data.qpos[18]-ref.t[0, 2])*1000])

    env.reset(ref.q[0], ref.t[0], ref.pad[0])
    # 单独进程中仅观察 mj_step，离开作用域立即恢复。默认回放逐元素复核。
    with patch.object(mj, "mj_step", record):
        state = np.stack([env.step(u) for u in ref.actions])
    sim = state[:, 16:]
    truth = ref.t[1:]
    xy = np.linalg.norm(sim[:, :2]-truth[:, :2], axis=1)*1000
    q = truth[:, 3:]
    angle = 2*np.arccos(np.clip(abs((sim[:, 3:]*q).sum(axis=1))/np.linalg.norm(q, axis=1), 0, 1))
    lift = 1000*(sim[:, 2]-ref.t[0, 2])
    stats = dict(case=case, max_tip_mm=depths[:, 0].max(), max_table_mm=depths[:, 1].max(),
                 lift_mm=lift.max(), lift_action=int(np.argmax(lift))+1,
                 end_xy_mm=xy[-1], end_angle_deg=np.degrees(angle[-1]))
    if case == "05":
        err = xy + 40*angle
        cuts = (78, 156, 254, 357, 460)
        stats["cost"] = np.mean([err[i:j].mean() for i, j in zip(cuts, cuts[1:])])
    return stats, state


def trial(values):
    info, _ = check("05", values)
    return dict(stiffness=values[0], damping=values[1], table_mu=values[2], tip_mu=values[3], **info)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--replay", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--sensitivity", action="store_true")
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    out = args.output
    out.mkdir(parents=True)
    src = Path(__file__)
    (out / src.name).write_bytes(src.read_bytes())
    params = args.replay / "parameters.yaml"
    assert yaml.safe_load(params.read_text())["settings"] == yaml.safe_load(CONFIG.read_text())
    summary = dict(replay=str(args.replay), sensitivity=args.sensitivity,
                   parameters_sha256=hashlib.sha256(params.read_bytes()).hexdigest(), cases={})
    for case in ("05", "04", "09", "fixed92"):
        with (out / f"{case}.csv").open("x", newline="") as fp:
            log = csv.writer(fp)
            log.writerow(["substep", "action", "geom_a", "geom_b", "gap_mm", "normal_N", "height_mm"])
            stats, state = check(case, log=log)
        with np.load(args.replay/"calibrated"/case/"states.npz", allow_pickle=False) as saved:
            np.testing.assert_array_equal(state, saved["qpos"][1:])
        summary["cases"][case] = stats
        print(json.dumps(stats), flush=True)
    (out / "diagnostic.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    if args.sensitivity:
        grid = itertools.product((35000, 50000, 70000, 85000), (150, 250, 300),
                                 (.45, .6, .7, .9), (.6, .9, 1.2, 1.6))
        with mp.get_context("spawn").Pool(args.workers) as pool:
            rows = list(pool.imap(trial, grid, chunksize=2))
        rows.sort(key=lambda row: row["cost"])
        with (out / "sensitivity05.csv").open("x", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        print(json.dumps(rows[0]), flush=True)


if __name__ == "__main__":
    main()
