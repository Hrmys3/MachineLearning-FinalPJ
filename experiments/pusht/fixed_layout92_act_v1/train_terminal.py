"""Fit a small last-stroke inverse response from completed development rollouts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from tip_xy import TipXYLimit


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tip_position(row):
    pose = row['sent_state']['left_ee_pose']
    return pose[:3] + Rotation.from_quat(np.roll(pose[3:], -1)).apply([.15757, 0, 0])


def fit_response(run):
    path = run / 'client/result.json'
    result = json.loads(path.read_text())
    rows = result['steps']
    assert result['ok'] and len(rows) > 350
    block = np.array([r['before']['objects']['t'][:2] for r in rows])
    goal = np.array(rows[0]['before']['objects']['target_t'][:2])
    tip = np.array([tip_position(r)[:2] for r in rows])
    # Displacement while the tool is touching the object, on the final push.
    movement = -np.diff(block[320:339, 1])
    active = movement > .0002
    tool = -np.diff(tip[320:339, 1])[active]
    dx = np.diff(block[320:339, 0])[active]
    dy = movement[active]
    if len(tool) < 2:
        raise ValueError(f'Insufficient last-stroke contact in {run}')
    logs = [json.loads(s) for s in (run/'server/action_events.jsonl').read_text().splitlines()]
    feature = logs[320]['components']['object_offset']
    previous = logs[330]['components'].get('terminal_xy', [0., 0.])
    return dict(path=str(path), sha256=digest(path), feature=feature, previous=previous,
                final_error=(goal-block[-1]).tolist(), yy=float(tool@dy), xx=float(tool@tool),
                yx=float(tool@dx), samples=len(tool))


def fit_visual_depth(model, runs, records, yy, yx):
    """Learn the remaining depth from causal camera measurements at four phases."""
    from mlpj.pusht.coverage import target_coverage
    from visual_retarget import VisualRetarget

    observer = VisualRetarget(model)
    steps = np.array([320, 326, 329, 331])
    measurements, labels = [], []
    for run, record in zip(runs, records):
        rows = json.loads((run/'client/result.json').read_text())['steps']
        objects = rows[-1]['after']['objects']
        pose = np.array(objects['t'])
        # Each label maximizes the actual contour metric along the observed
        # translation direction, while keeping the observed final yaw.
        prior = record['previous'][1]
        options = np.linspace(-.006, .006, 49)
        scores = []
        for depth in options:
            displaced = pose.copy()
            displaced[:2] += (depth-prior)*np.array([-yx, yy])
            scores.append(target_coverage(displaced, objects['target_t']))
        labels.append(options[np.argmax(scores)])
        y = []
        for t in steps:
            with np.load(run/'server'/f'received_observation_{t+1:04d}.npz') as im:
                estimate, score = observer.estimate(im, rows[t]['sent_state']['left_ee_pose'])
            y.append(estimate[1] if score >= .5 else np.nan)
        measurements.append(y)
    centers, gains = [], []
    for y in np.array(measurements).T:
        ok = np.isfinite(y)
        if ok.sum() < 2:
            raise ValueError('Insufficient reliable camera observations')
        avg = y[ok].mean()
        x = y[ok]-avg
        # Ridge with a 3 mm observation scale; guard the sign of Y feedback.
        gain = x @ (np.array(labels)[ok]-np.mean(labels)) / (x@x + .003**2)
        centers.append(avg)
        gains.append(np.clip(gain,-1/yy,0))
    model.update(depth_steps=steps, depth_centers=np.array(centers), depth_gains=np.array(gains),
                 depth_mean=np.mean(labels))
    return dict(depth_labels=labels, depth_centers=centers, depth_gains=gains,
                camera_y=[[float(v) if np.isfinite(v) else None for v in row] for row in measurements])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--runs', type=Path, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--mode', choices=['depth','coupled','visual-depth'], required=True)
    args = p.parse_args()
    with np.load(args.base/'head.npz') as f:
        model = dict(f)
    report = json.loads((args.base/'report.json').read_text())
    assert digest(args.base/'head.npz') == report['head_sha256']
    records = [fit_response(run) for run in args.runs]
    yy = sum(r['yy'] for r in records)/sum(r['xx'] for r in records)
    yx = sum(r['yx'] for r in records)/sum(r['xx'] for r in records)
    if yy <= .1:
        raise ValueError('Unreliable longitudinal response')
    features = np.array([r['feature'][:2] for r in records])
    center = features.mean(axis=0)
    labels = []
    for r in records:
        ex, ey = r['final_error']
        # Negative Y penetration tends to move the T in positive X as well.
        delta_y = ey / yy
        delta_x = 0 if args.mode == 'depth' else ex + yx * delta_y
        labels.append(np.asarray(r['previous']) + [delta_x, delta_y])
    coef = np.zeros((3, 2))
    coef[0] = np.mean(labels, axis=0)
    if args.mode == 'visual-depth':
        report.update(fit_visual_depth(model,args.runs,records,yy,yx))
        coef[0] = [0., model['depth_mean']]
    with np.load('outputs/pusht/checks/fixed92_fusion_offline_v1/predictions.npz') as f:
        targets = f['target']
    robot = TipXYLimit(Path('outputs/pusht/checks/push92_expert_aujnbr8m/upstream/Assets/Robots/x5/X5A.urdf'), .05)
    initial = json.loads((args.runs[0]/'client/result.json').read_text())['steps'][0]['sent_state']
    world = Rotation.from_quat(np.roll(initial['left_ee_pose'][3:],-1)).as_matrix() @ robot.fk(initial['left_arm_joint_state'])[1].T
    maps = np.zeros((len(targets),6,2))
    for i in range(305,346):
        pos, rot, origins, axes = robot.fk(targets[i,:6])
        tip = pos + rot @ np.array([.15757,0,0])
        jac = np.vstack((world @ np.cross(axes,tip-origins).T, .18*world@np.array(axes).T))
        maps[i] = jac.T @ np.linalg.solve(jac@jac.T + 1e-5*np.eye(6), np.eye(6)[:,:2])
        # Move the contact line sideways before contact. Add depth during the push.
        maps[i,:,0] *= np.clip(min((i-305)/15,(345-i)/9),0,1)
        maps[i,:,1] *= np.clip(min((i-324)/7,(345-i)/9),0,1)
    model.update(terminal_maps=maps, terminal_coef=coef, terminal_center=center)
    args.output.mkdir(parents=True, exist_ok=False)
    dest=args.output/'head.npz'
    np.savez(dest,**model)
    report.update(parent_sha256=report['head_sha256'], head_sha256=digest(dest),
                  terminal_mode=args.mode, observations=records, y_response=yy,
                  cross_response=yx, coef=coef.tolist(), trainer_sha256=digest(Path(__file__)))
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(args.mode, yy, yx, coef.tolist(), flush=True)


if __name__ == '__main__':
    main()
