"""Project fixed92 left-arm targets onto a world-XY disk at the link8 fingertip."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation


class TipXYLimit:
    dt = 0.04
    # Centroid of the distal face vertices of link8.STL, in link8 coordinates.
    face = np.array([0.0710000023, 0.02374442, 0.00010352])

    def __init__(self, urdf: Path, speed: float):
        self.speed = speed
        self.budget = speed * self.dt
        root = ET.parse(urdf)
        self.joints = []
        self.bounds = []
        for i in range(1, 7):
            joint = root.find(f"joint[@name='joint{i}']")
            origin = joint.find('origin')
            xyz = np.fromstring(origin.get('xyz'), sep=' ')
            rot = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy'), sep=' ')).as_matrix()
            axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ')
            self.joints.append((xyz, rot, axis))
            self.bounds.append(tuple(float(joint.find('limit').get(k)) for k in ('lower', 'upper')))
        finger = root.find("joint[@name='joint8']")
        origin = finger.find('origin')
        assert np.allclose(np.fromstring(origin.get('rpy'), sep=' '), 0)
        self.offset = np.fromstring(origin.get('xyz'), sep=' ') + self.face
        self.slide = np.fromstring(finger.find('axis').get('xyz'), sep=' ')
        self.reset()

    def reset(self):
        self.previous = None

    def fk(self, q):
        pos, rot = np.zeros(3), np.eye(3)
        origins, axes = [], []
        for angle, (xyz, fixed, axis) in zip(q, self.joints):
            pos = pos + rot @ xyz
            rot = rot @ fixed
            origins.append(pos)
            axes.append(rot @ axis)
            rot = rot @ Rotation.from_rotvec(axis * angle).as_matrix()
        return pos, rot, origins, axes

    def project(self, state, action):
        q = np.asarray(state['left_arm_joint_state'], dtype=float)
        raw = np.asarray(action['left_arm_joint_state'], dtype=float)
        pose = np.asarray(state['left_ee_pose'])
        wrist = Rotation.from_quat(np.roll(pose[3:], -1)).as_matrix()
        # The X5 control manager maps normalized aperture to [-0.010, 0.044] m.
        def offset(x):
            return self.offset + self.slide * (-0.010 + 0.054 * np.clip(x[0], 0, 1))

        if self.previous is None:
            pos, rot, _, _ = self.fk(q)
            self.previous_q = q.copy()
            self.world = wrist @ rot.T
            self.translation = pose[:3] - self.world @ pos
            self.previous = (pose[:3] + wrist @ offset(state['left_ee_joint_state']))[:2]
        local = offset(action['left_ee_joint_state'])

        def geometry(x):
            pos, rot, origins, axes = self.fk(x)
            tip = pos + rot @ local
            jac = self.world @ np.cross(axes, tip - origins).T
            return (self.world @ tip + self.translation)[:2], jac[:2]

        center = self.previous
        raw_xy, _ = geometry(raw)
        raw_step = np.linalg.norm(raw_xy - center)
        cmd = raw.astype(np.float32)
        iterations = attempts = 0
        if raw_step > self.budget:
            radius = self.budget * 0.9999

            def constraint(x):
                xy, _ = geometry(x)
                return (radius**2 - np.sum((xy-center)**2)) / (2*radius)

            def jacobian(x):
                xy, jac = geometry(x)
                return -(xy-center) @ jac / radius

            for seed in (self.previous_q, raw, q):
                attempts += 1
                fit = minimize(lambda x: 0.5 * np.sum((x-raw)**2), seed, jac=lambda x: x-raw,
                               method='SLSQP', bounds=self.bounds, constraints=[
                                   dict(type='ineq', fun=constraint, jac=jacobian)],
                               options=dict(ftol=1e-9, maxiter=150))
                iterations += int(fit.nit)
                candidate_xy, _ = geometry(fit.x.astype(np.float32))
                if fit.success and np.linalg.norm(candidate_xy-center) <= self.budget:
                    cmd = fit.x.astype(np.float32)
                    break
            else:
                raise RuntimeError(f'left tip projection failed: {fit.message}')
        xy, _ = geometry(cmd)
        step = float(np.linalg.norm(xy-center))
        if not np.isfinite(step) or step > self.budget + 1e-7:
            raise ValueError(f'infeasible left tip step {step}')
        self.previous_q = cmd.copy()
        self.previous = xy
        return dict(action, left_arm_joint_state=cmd), dict(
            previous_xy=center.tolist(), raw_xy=raw_xy.tolist(), sent_xy=xy.tolist(),
            raw_speed_mps=float(raw_step/self.dt), sent_speed_mps=step/self.dt, iterations=iterations, attempts=attempts)
