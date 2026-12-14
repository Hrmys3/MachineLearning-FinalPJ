"""原始实发指令的跨引擎开环比较。没有策略推理或物体逐帧写回。"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import traceback

import mujoco as mj
import numpy as np
import yaml

from mlpj.pusht.mj_env import ARMS, CONFIG, FINGERS, ROBOT, ROOT, PushTEnv
from mlpj.pusht.mj_reference import load_reference
from mlpj.pusht.coverage import CoverageTracker, target_coverage

CASES = ("05", "first05", "04", "09", "fixed92", "negative00")
PROTOCOL = ROOT / "configs/pusht/eval_protocol_v1.yaml"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def angle(p, q):
    a = np.asarray(p)[..., 3:]
    b = np.asarray(q)[..., 3:]
    cos = (a*b).sum(axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    return np.degrees(2*np.arccos(np.clip(abs(cos), 0, 1)))


def xy(p, q):
    return 1000 * np.linalg.norm(p[..., :2]-q[..., :2], axis=-1)


def pose(d, name):
    b = d.body(name)
    return np.r_[b.xpos, b.xquat]


def tips(d):
    # 同现有实验 tip_xy.py，link8 最远端面顶点中心。
    return np.array([d.body(arm+"link8").xpos + d.body(arm+"link8").xmat.reshape(3, 3)
                     @ [.0710000023, .02374442, .00010352] for arm in ("L", "R")])


def first(mask):
    idx = np.flatnonzero(mask)
    return int(idx[0])+1 if len(idx) else None


def score(poses, pad, cfg):
    tracker = CoverageTracker(poses[0, 2], cfg["threshold"], cfg["consecutive_actions"],
                              cfg["require_no_lift_above_initial_m"])
    for i in range(1, len(poses)):
        tracker.observe(i, poses[i], pad[i])
    stat = tracker.summary(target_coverage(poses[0], pad[0]))
    stat.update(first_move=first(xy(poses[1:], poses[0]) > 1.),
                longest=max(x["eligible_streak"] for x in tracker.rows),
                max_lift_mm=float(1000 * np.max(poses[:, 2]-poses[0, 2])))
    return stat, tracker.rows


def save_table(path, rows):
    with path.open("x", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def rms(a):
    return float(np.sqrt(np.mean(a*a)))


def compare(ref, env, path, protocol):
    path.mkdir(parents=True)
    q, t, pad = ref.q, ref.t, ref.pad
    m, d = env.model, env.data
    env.reset(q[0], t[0], pad[0])
    cfg = protocol["coverage"]
    real, original = score(t, pad, cfg)
    ref_cov_err = float(max(abs(row["coverage"]-c) for row, c in zip(original, ref.coverage)))
    if ref_cov_err > 1e-5:
        raise ValueError(f"轨迹 {ref.metadata['name']} 参考评分不符 {ref_cov_err}")
    # 独立 mjData 只做同一 URDF 的参考正解，绝不写入回放环境。
    fk = mj.MjData(m)
    home = np.array([pose(d, key) for key in ("Llink6", "Rlink6")])
    state = [d.qpos.copy()]
    link_err, tip_err, returned = [], [], []
    for i, action in enumerate(ref.actions, 1):
        state.append(env.step(action, monitor=True))
        fk.qpos[:16] = q[i]
        mj.mj_kinematics(m, fk)
        cur = np.stack([pose(d, key) for key in ("Llink6", "Rlink6")])
        goal = np.stack([pose(fk, key) for key in ("Llink6", "Rlink6")])
        link_err.append(1000 * np.linalg.norm(cur[:, :3]-goal[:, :3], axis=1))
        tip_err.append(1000 * np.linalg.norm(tips(d) - tips(fk), axis=1))
        returned.append(bool(np.all(abs(cur[:, :3]-home[:, :3]) <= .15) and
                             np.all(angle(cur, home) <= 20)))
    if abs(d.time-.04*len(ref.actions)) > 1e-7:
        raise RuntimeError("控制时间错误")
    state = np.stack(state)
    fixed_pad = np.tile(env.pad, (len(state), 1))
    local, rows = score(state[:, 16:], fixed_pad, cfg)
    errxy = xy(state[:, 16:], t)[1:]
    errdeg = angle(state[:, 16:], t)[1:]
    errq = state[1:, :16]-q[1:]
    eef = np.max(link_err, axis=1)
    tip = np.max(tip_err, axis=1)
    measured = ref.metadata["gripper_measured"]
    move = real["first_move"]
    before = min((move or len(rows)+1)-1,
                 env.first_contact[0]-1 if env.first_contact else len(rows))
    if before == 0:
        raise ValueError("参考轨迹无接触前样本")
    # 记录近似原生条件，不改变回放时长。与持续覆盖分开计。
    at_goal = (xy(state[:, 16:], env.pad)[1:] < 7) & (angle(state[:, 16:], env.pad)[1:] < 7)
    no_lift = np.maximum.accumulate(state[1:, 18]-state[0, 18]) <= .01
    native = at_goal & no_lift & np.asarray(returned)
    for i, row in enumerate(rows):
        row.update(reference_coverage=ref.coverage[i], xy_error_mm=errxy[i],
                   rotation_error_deg=errdeg[i], arm_rmse_mrad=1000*rms(errq[i, ARMS]),
                   max_link6_delta_mm=eef[i], max_link8_tip_delta_mm=tip[i] if measured else None,
                   home=returned[i], approx_native=bool(native[i]))
    save_table(path / "steps.csv", rows)
    np.savez_compressed(path / "states.npz", actions=ref.actions, qpos=state,
                        ref_q=q, ref_t=t, ref_pad=pad, link6_error_mm=link_err,
                        link8_tip_error_mm=tip_err if measured else np.array([]))
    summary = dict(reference=real, local=local, inputs=ref.metadata,
                   initial_layout="first recorded poses", steps=len(rows), dt=m.opt.timestep,
                   sim_seconds=d.time, first_contact=env.first_contact,
                   approx_native_first=first(native), approx_native_final=bool(native[-1]),
                   max_reference_coverage_error=ref_cov_err,
                   pre_steps=before,
                   finger_min_mm=float(1000 * np.min(state[1:, FINGERS])),
                   finger_max_mm=float(1000 * np.max(state[1:, FINGERS])),
                   max_arm_action_speed=float(np.max(abs(np.diff(state[:, ARMS], axis=0)))/.04),
                   arm_pre_rmse_mrad=1000*rms(errq[:before, ARMS]),
                   right_pre_rmse_mrad=1000*rms(errq[:before, 8:14]),
                   link6_pre_max_mm=float(max(eef[:before])),
                   jaw_pre_rmse_mm=1000*rms(errq[:before, FINGERS]) if measured else None,
                   tip_pre_max_mm=float(max(tip[:before])) if measured else None,
                   end_xy_mm=errxy[-1], end_deg=errdeg[-1],
                   end_to_goal_mm=float(xy(state[-1, 16:], env.pad)),
                   end_to_goal_deg=float(angle(state[-1, 16:], env.pad)),
                   xy_mean_mm=float(errxy.mean()), rotation_mean_deg=float(errdeg.mean()),
                   landmarks={str(i): dict(mm=errxy[i-1], deg=errdeg[i-1])
                              for i in ([move, move+5, move+10, move+20] +
                                        ([156] if "05" in ref.metadata["name"] else []) if move else [])
                              if i <= len(rows)})
    (path / "result.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    cli.add_argument("--config", type=Path, default=CONFIG)
    args = cli.parse_args()
    path = args.output
    if len(set(args.cases)) != len(args.cases):
        cli.error("重复轨迹")
    path.mkdir(parents=True)
    settings = yaml.safe_load(args.config.read_text())
    protocol = yaml.safe_load(PROTOCOL.read_text())
    src = ROOT/"src/mlpj/pusht"
    files = [Path(__file__).resolve(), args.config.resolve(), PROTOCOL, ROBOT/"X5A.urdf",
             *sorted((ROBOT/"meshes").glob("*.STL")),
             *(src/name for name in ("mj_env.py", "mj_reference.py", "coverage.py"))]
    manifest = dict(settings=settings, cases=args.cases, mujoco=mj.__version__, numpy=np.__version__,
                    mode="open loop, no feedback or policy", training=False,
                    commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in files})
    (path/"parameters.yaml").write_text(yaml.safe_dump(manifest, allow_unicode=True))
    (path/"sources").mkdir()
    for p in files:
        if p.suffix in (".py", ".yaml"):
            (path/"sources"/p.name).write_bytes(p.read_bytes())
    rows, errors = [], []
    for version in ("base", "calibrated"):
        env = PushTEnv(settings=settings[version])
        (path/f"{version}.xml").write_text(env.xml)
        for name in args.cases:
            folder = path/version/name
            try:
                report = compare(load_reference(name), env, folder, protocol)
                local, real = report["local"], report["reference"]
                row = dict(case=name, config=version, n=report["steps"],
                           ref_move=real["first_move"], sim_move=local["first_move"],
                           ref_end=real["coverage_final"], sim_end=local["coverage_final"],
                           sim_peak=local["coverage_max"], streak=local["longest"],
                           end_xy_mm=report["end_xy_mm"], end_deg=report["end_deg"],
                           xy_mean_mm=report["xy_mean_mm"], angle_mean=report["rotation_mean_deg"],
                           approx_native=report["approx_native_first"],
                           pre_arm_mrad=report["arm_pre_rmse_mrad"], max_pre_link6_mm=report["link6_pre_max_mm"],
                           pre_jaw_mm=report["jaw_pre_rmse_mm"], max_pre_tip_mm=report["tip_pre_max_mm"],
                           contact_action=report["first_contact"][0] if report["first_contact"] else None,
                           xy_move_plus_20_mm=report["landmarks"][str(real["first_move"]+20)]["mm"]
                           if real["first_move"] and real["first_move"]+20 <= report["steps"] else None)
                rows.append(row)
                print(name, version, "dXY mm", round(row["end_xy_mm"], 2), "deg", round(row["end_deg"], 2),
                      "coverage", round(row["sim_end"], 4), "streak", row["streak"], flush=True)
            except Exception:
                errors.append(dict(case=name, config=version, error=traceback.format_exc()))
                print(errors[-1], flush=True)
    if rows:
        save_table(path/"summary.csv", rows)
    (path/"status.json").write_text(json.dumps(dict(planned=2*len(args.cases), completed=len(rows),
                                                  errors=errors), indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
