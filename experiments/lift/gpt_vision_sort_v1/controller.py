"""Closed-loop RGB picker. Inputs are camera pixels, robot proprioception and the step clock."""
from collections import deque

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


# Orthographic camera and nominal part dimensions. The track parameters are not inputs.
SCALE = .8 / 320
PLATE_OFFSET = .078
PARK = np.array([-.22, -.235, 1.005])
DOWN = Rotation.from_quat([1, 0, 0, 0])
cv2.setNumThreads(1)


def pixel(xy):
    return [round(159.5+xy[0]/SCALE, 2), round(159.5-xy[1]/SCALE, 2)]


def world(uv):
    return (np.asarray(uv)-159.5)*np.array([SCALE, -SCALE])


def detect(rgb):
    """Separate roughly square block tops and long narrow tray end plates in the same hue."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    blocks, bins = [None]*3, [None]*3
    for i, (lo, hi) in enumerate(((12, 36), (87, 128), (40, 80))):
        mask = cv2.inRange(hsv, (lo, 95, 55), (hi, 255, 255))
        n, _, stats, centers = cv2.connectedComponentsWithStats(mask)
        for k in range(1, n):
            x, y, w, h, area = stats[k]
            if 6 <= w <= 10 and 49 <= h <= 58 and area >= 310 and x > 185:
                bins[i] = pixel(world(centers[k])-[PLATE_OFFSET, 0])
            if 14 <= w <= 19 and 14 <= h <= 19 and area >= 205:
                blocks[i] = centers[k].round(2).tolist()
    return blocks, bins


class Track:
    """Fit horizontal harmonic motion to the last four seconds of RGB observations."""

    def __init__(self):
        self.samples = deque(maxlen=41)
        self.model = None

    def update(self, t, uv):
        if uv is None:
            return
        x, y = world(uv)
        self.samples.append((t, x, y))
        if len(self.samples) < 12:
            return
        times, xs, ys = np.asarray(self.samples).T
        dt = times-t
        best = None
        for w in np.arange(.9, 2.01, .025):
            a = np.column_stack((np.ones(len(dt)), np.cos(w*dt), np.sin(w*dt)))
            coef = np.linalg.lstsq(a, xs, rcond=None)[0]
            loss = float(np.sum((a@coef-xs)**2))
            if best is None or loss < best[0]:
                best = (loss, w, coef)
        _, w, coef = best
        self.model = (t, w, *coef, float(np.median(ys)))

    def predict(self, t):
        t0, w, base, a, b, y = self.model
        phi = (t-t0)*w
        c, s = np.cos(phi), np.sin(phi)
        return np.array([base+a*c+b*s, y]), float(w*(-a*s+b*c))


class Policy:
    def __init__(self, mode="tracking"):
        if mode not in ("tracking", "blind", "recover"):
            raise ValueError(mode)
        self.mode = mode
        self.expedite = False
        self.tracks = [Track() for _ in range(3)]
        self.phase, self.start, self.target = "scan", 0, None
        self.candidates = {}
        self.placed = set()
        self.attempts = [0]*3
        self.pick, self.frozen = None, None
        self.blocks = self.bins = [None]*3

    def switch(self, phase, step):
        self.phase, self.start = phase, step

    def act(self, step, robot, rgb):
        t = step / 20
        pos = np.asarray(robot["pos"])
        gap = abs(robot["fingers"][0]-robot["fingers"][1])
        rot = Rotation.from_quat(robot["quat"])
        if rgb is not None:
            self.blocks, self.bins = detect(rgb)
            for i, tr in enumerate(self.tracks):
                tr.update(t, self.bins[i])
                if self.blocks[i] is not None and self.blocks[i][0] < 148 and i not in self.placed:
                    if self.target != i or self.phase in ("scan", "approach", "retry"):
                        self.candidates[i] = world(self.blocks[i])

        age, i, phase = step-self.start, self.target, self.phase
        goal, g, limit = PARK, -1, .9
        velocity, lead, reason = None, None, None
        if phase == "scan":
            options = [j for j in self.candidates if self.tracks[j].model is not None]
            if options and (len(options)+len(self.placed) == 3 or age > 32):
                def distance(j):
                    p = self.candidates[j]
                    return np.linalg.norm(pos[:2]-p) + .7*np.linalg.norm(p-self.tracks[j].predict(t)[0])
                self.target = min(options, key=distance)
                self.pick = self.candidates[self.target].copy()
                self.attempts[self.target] += 1
                self.switch("approach", step+1)
        elif phase == "approach":
            self.pick = self.candidates[i].copy()
            goal = np.r_[self.pick, .909 if self.expedite else .955]
            if np.linalg.norm(pos-goal) < .009:
                self.switch("descend", step+1)
        elif phase == "descend":
            goal, limit = np.r_[self.pick, .824], .68
            if np.linalg.norm(pos-goal) < (.0045 if self.expedite else .003):
                self.switch("close", step+1)
        elif phase == "close":
            goal, g = np.r_[self.pick, .824], 1
            if age >= (11 if self.expedite else 13):
                if .026 < gap < .054:
                    self.switch("lift", step+1)
                else:
                    reason = "empty_grip"
                    self.expedite = self.mode == "recover"
                    self.switch("retry", step+1)
        elif phase == "lift":
            goal, g, limit = np.r_[self.pick, .985], 1, .86 if self.expedite else .72
            if gap < .024:
                reason = "slip"
                self.switch("retry", step+1)
            elif pos[2] > (.954 if self.expedite else .977):
                self.frozen = self.tracks[i].predict(t)[0]
                self.switch("carry", step+1)
        elif phase in ("carry", "track", "release"):
            tr = self.tracks[i]
            lead, velocity = tr.predict(t+.16)
            center, _ = tr.predict(t)
            if self.mode == "blind":
                lead = center = self.frozen
            if phase == "carry":
                goal, g = np.r_[lead, .985], 1
                if np.linalg.norm(pos[:2]-center) < .023:
                    self.switch("track", step+1)
            elif phase == "track":
                goal, g = np.r_[lead, .939], 1
                # Require a usable speed window through opening, free flight and landing.
                speeds = [tr.predict(t+dt)[1] for dt in (.32, .39, .46, .51)]
                ready = step/20-tr.samples[-1][0] <= .31 and min(map(abs, speeds)) >= .054
                if self.mode == "blind":
                    ready = True
                if ready and np.linalg.norm(pos-goal) < .026 and abs(pos[2]-.939) < .004:
                    self.switch("release", step+1)
                    reason = "intercept"
            else:
                goal = np.r_[lead, .939]
                if age >= 8:
                    self.switch("retreat", step+1)
            if phase != "release" and gap < .024:
                reason = "slip"
                self.switch("retry", step+1)
        elif phase == "retry":
            goal = np.r_[self.pick, .985]
            if self.expedite and age < 20:
                # Pull back toward the base to uncover the pick site. Reuse only a
                # current detection after the open fingers have cleared the tabletop.
                goal = np.r_[self.pick[0]-.050, self.pick[1], .926]
                if (pos[2] > .891 and gap > .062 and rgb is not None
                        and self.blocks[i] is not None and self.blocks[i][0] < 148):
                    self.pick = world(self.blocks[i])
                    self.attempts[i] += 1
                    reason = "reacquired"
                    self.switch("approach", step+1)
            elif age >= 20 and pos[2] > .96:
                self.candidates.pop(i, None)
                self.target = None
                self.switch("scan", step+1)
        elif phase == "retreat":
            goal = np.r_[-.135, pos[1], 1.0]
            if age >= 13 and rgb is not None:
                b, r = self.blocks[i], self.bins[i]
                if b is not None and r is not None and np.all(np.abs(world(b)-world(r)) < [.060, .055]):
                    self.placed.add(i)
                    self.candidates.pop(i, None)
                    self.target = None
                    reason = "visually_confirmed"
                    self.switch("park" if len(self.placed)==3 else "scan", step+1)
                elif age > 27:
                    reason = "unconfirmed"
                    self.switch("retry", step+1)
        elif phase == "park" and np.linalg.norm(pos-goal) < .010:
            self.switch("done", step+1)

        xyz = np.clip((goal-pos)*24., -limit, limit)
        twist = np.clip(1.45*(DOWN*rot.inv()).as_rotvec(), -.28, .28)
        action = np.r_[xyz, twist, g]
        return dict(step=step, phase=phase, target=i, blocks_px=self.blocks, bins_px=self.bins,
                    aim_px=pixel(goal[:2]), goal=goal.tolist(), velocity=velocity,
                    reason=reason, placed=sorted(self.placed), action=action.tolist())
