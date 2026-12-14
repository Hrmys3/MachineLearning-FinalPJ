"""Post-hoc pouring measurements at every 2 ms physics tick."""
import math
from collections import Counter, deque

import numpy as np

from scene import BALLS, BIN_H, FLOOR, HALF_X, HALF_Y, RADIUS, STEPS, TABLE


DT = .002
MIN_SPEED = .05
SOFT = .002  # Allow up to 2 mm of soft contact penetration at a wall or floor.
GRACE = 10   # Up to 20 ms without four simultaneous finger contacts.


class Metrics:
    def __init__(self, env):
        self.env = env
        self.sim = env.sim
        model = self.sim.model
        self.names = [model.geom_id2name(i) or "" for i in range(model.ngeom)]
        self.fingers = []
        for robot in env.robots:
            parts = robot.gripper["right"].important_geoms
            self.fingers.append([{model.geom_name2id(g) for g in parts[side]}
                                 for side in ("left_finger", "right_finger")])
        self.handles = [{model.geom_name2id(g) for g in group}
                        for group in (env.pot.handle0_geoms, env.pot.handle1_geoms)]
        self.marble = [model.body_name2id(f"marble{i}") for i in range(len(BALLS))]
        self.ball_geom = {model.geom_name2id(f"marble{i}_sphere"): i for i in range(len(BALLS))}
        self.receiver = model.body_name2id("receiver")
        self.events = [dict(exit=None, entry=None, floor=None) for _ in BALLS]
        self.bumps = Counter()
        self.ticks = self.bad_ticks = self.window_bad = self.dual_ticks = 0
        self.air_gap = self.max_air_gap = self.air_loss = self.retain = self.best_retain = 0
        self.last_dual = -GRACE - 1
        self.max_tilt = self.speed = 0.
        self.tail = deque(maxlen=125)  # Final quarter second of pot pose.
        self.previous_y = float(self.sim.data.body_xpos[self.receiver, 1])
        self.row, self.local, self.relative, _, _ = self.read()
        self.step_sim = self.sim.step
        self.sim.step = self.sample

    def contacts(self):
        touching = [set(), set()]
        floor, bumps = set(), set()
        table = False
        for c in self.sim.data.contact[:self.sim.data.ncon]:
            i, j = int(c.geom1), int(c.geom2)
            a, b = self.names[i], self.names[j]
            if j in self.ball_geom or b.startswith("gripper") or a.startswith("pot_"):
                i, j, a, b = j, i, b, a
            if i in self.ball_geom and b.startswith(("pot_", "marble", "receiver_")):
                if b == "receiver_base":
                    floor.add(self.ball_geom[i])
                continue
            if a == "table_collision" and (b == "pot_base" or b.startswith("pot_body")):
                table = True
                continue
            if "table_collision" in (a, b) and (a.startswith("receiver_") or b.startswith("receiver_")):
                continue
            if a.startswith(("gripper0_", "gripper1_")):
                arm = int(a[7])
                if j in self.handles[arm] and any(i in side for side in self.fingers[arm]):
                    touching[arm].add(i)
                    continue
            bumps.add(" / ".join(sorted((a, b))))
        grips = [all(side & t for side in hand) for t, hand in zip(touching, self.fingers)]
        return table, touching, grips, floor, bumps

    def read(self):
        data = self.sim.data
        p = data.body_xpos[self.env.pot_body_id]
        rot = data.body_xmat[self.env.pot_body_id].reshape(3, 3)
        balls = data.body_xpos[self.marble]
        local = (balls - p) @ rot
        box = data.body_xpos[self.receiver]
        relative = balls - box  # Receiver translates along world Y without rotating.
        in_pot = (np.abs(local[:, :2]) <= .060).all(axis=1)
        in_pot &= (local[:, 2] >= -.060) & (local[:, 2] <= .070)
        inside = (np.abs(relative[:, :2]) + RADIUS <= np.array([HALF_X, HALF_Y]) + SOFT).all(axis=1)
        inside &= (relative[:, 2] >= FLOOR + RADIUS - SOFT) & (relative[:, 2] <= BIN_H - RADIUS)
        table, touching, grips, floor, bumps = self.contacts()
        height = p[2] - TABLE - .07 * np.abs(rot[2]).sum()
        tilt = math.degrees(math.acos(np.clip(rot[2, 2], -1, 1)))
        if table and tilt > 10:
            bumps.add("tilted pot / table_collision")
        row = dict(pot_x_mm=float(p[0]*1000), pot_y_mm=float(p[1]*1000), pot_z_mm=float(p[2]*1000),
                   height_mm=float(height*1000), tilt_deg=tilt, receiver_y_mm=float(box[1]*1000),
                   receiver_v_mm_s=self.speed*1000, in_bin=int(inside.sum()), in_pot=int(in_pot.sum()),
                   a_touch=int(bool(touching[0])), b_touch=int(bool(touching[1])),
                   a_grasp=int(grips[0]), b_grasp=int(grips[1]), dual_grasp=int(all(grips)),
                   table=int(table))
        return row, local, relative, floor, bumps

    def sample(self):
        self.step_sim()
        self.ticks += 1
        y = float(self.sim.data.body_xpos[self.receiver, 1])
        self.speed = (y - self.previous_y) / DT
        self.previous_y = y
        row, local, relative, floor, bumps = self.read()
        self.bumps.update(bumps)
        self.bad_ticks += bool(bumps)
        self.window_bad += bool(bumps)
        self.max_tilt = max(self.max_tilt, row["tilt_deg"])
        if row["dual_grasp"]:
            self.last_dual = self.ticks
            self.dual_ticks += 1
        airborne = row["height_mm"] > 10
        self.air_gap = self.air_gap + 1 if airborne and not row["dual_grasp"] else 0
        self.max_air_gap = max(self.max_air_gap, self.air_gap)
        self.air_loss += self.air_gap > 0
        held = self.ticks - self.last_dual <= GRACE
        self.tail.append((row["pot_x_mm"], row["pot_y_mm"], row["pot_z_mm"], row["tilt_deg"]))
        for i, event in enumerate(self.events):
            if event["exit"] is None and self.local[i, 2] <= .070 < local[i, 2]:
                at_mouth = np.max(np.abs(local[i, :2])) <= .060 + SOFT
                event["exit"] = dict(tick=self.ticks, tilt_deg=row["tilt_deg"],
                                     dual_pour=bool(held and airborne and at_mouth and row["tilt_deg"] > 15))
            x, dy, z = relative[i]
            if event["entry"] is None and self.relative[i, 2] > BIN_H >= z:
                if abs(x) <= HALF_X and abs(dy) <= HALF_Y:
                    event["entry"] = self.point(x, dy)
            if i in floor and event["floor"] is None:
                event["floor"] = self.point(x, dy)
        self.local, self.relative, self.row = local, relative, row
        self.retain = self.retain + 1 if row["in_bin"] == len(BALLS) else 0
        self.best_retain = max(self.best_retain, self.retain)

    def point(self, x, y):
        return dict(tick=self.ticks, dx_mm=float(x*1000), dy_mm=float(y*1000),
                    error_mm=math.hypot(x, y)*1000, receiver_v_mm_s=self.speed*1000)

    @staticmethod
    def landed(event):
        entry, floor = event["entry"], event["floor"]
        return bool(entry and floor and entry["tick"] < floor["tick"]
                    and min(abs(p["receiver_v_mm_s"]) for p in (entry, floor)) >= MIN_SPEED*1000 - 1e-6)

    def measure(self, step):
        record = dict(step=step, **self.row, collision=int(self.window_bad > 0),
                      landed=sum(self.landed(e) for e in self.events), retain_s=self.retain*DT)
        self.window_bad = 0
        return record

    def summary(self, rows):
        n = len(rows) - 1
        if self.ticks != n*25 or self.env.model_timestep != DT:
            raise ValueError("Expected 25 physics ticks of 2 ms per control step")
        poured = sum(bool(e["exit"] and e["exit"]["dual_pour"] and e["entry"]
                          and e["exit"]["tick"] <= e["entry"]["tick"]) for e in self.events)
        last = rows[-1]
        seated = last["table"] and last["tilt_deg"] <= 5
        held = last["dual_grasp"] and last["height_mm"] > 10
        stable = len(self.tail) == self.tail.maxlen and np.all(np.ptp(self.tail, axis=0) <= [10, 10, 10, 5])
        checks = dict(complete=n == STEPS, poured=poured == len(BALLS), moving_landings=last["landed"] == len(BALLS),
                      retained_2s=self.retain >= 1000, no_collision=self.bad_ticks == 0,
                      pot_controlled=self.max_air_gap <= GRACE, pot_secure=bool((held or seated) and stable))
        return dict(success=all(checks.values()), checks=checks, steps=n, ticks=self.ticks, balls=self.events,
                    poured=poured, landed=last["landed"], final_in_bin=last["in_bin"],
                    terminal_retained_s=self.retain*DT, longest_retained_s=self.best_retain*DT,
                    max_tilt_deg=self.max_tilt, dual_grasp_s=self.dual_ticks*DT,
                    air_without_dual_ticks=self.air_loss, longest_air_gap_s=self.max_air_gap*DT,
                    collision_ticks=self.bad_ticks, collision_pairs=dict(self.bumps))
