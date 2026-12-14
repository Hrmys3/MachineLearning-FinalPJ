"""Score one marble per matching moving bin at every 2 ms physics tick."""
import math
from collections import Counter, deque

import numpy as np

from scene import BALLS, BIN_H, FLOOR, HALF_X, HALF_Y, RADIUS, STEPS, TABLE


DT = .002
SOFT = .002  # Allow 2 mm of soft contact penetration at a wall or floor.
GRACE = 10   # Up to 20 ms without four simultaneous finger contacts.
MIN_GAP = 250  # At least 500 ms between consecutive first exits.
MIN_SPEED_MM_S = 50.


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
        self.box = [model.body_name2id(f"receiver{i}") for i in range(len(BALLS))]
        self.box_geom = {j: i for i in range(len(BALLS)) for j, name in enumerate(self.names)
                         if name.startswith(f"receiver{i}_")}
        self.events = [dict(exit=None, entry=None, floor=None, wrong_box=None) for _ in BALLS]
        self.bumps = Counter()
        self.ticks = self.bad_ticks = self.window_bad = self.dual_ticks = 0
        self.air_gap = self.max_air_gap = self.air_loss = self.retain = self.best_retain = 0
        self.last_dual = -GRACE - 1
        self.max_tilt = 0.
        self.tail = deque(maxlen=125)  # Final quarter second of pot pose.
        self.previous_y = self.sim.data.body_xpos[self.box, 1].copy()
        self.row, self.local, self.relative, _, _ = self.read()
        self.step_sim = self.sim.step
        self.sim.step = self.sample

    def wrong_box(self, ball, box, reason):
        if self.events[ball]["wrong_box"] is None:
            self.events[ball]["wrong_box"] = dict(tick=self.ticks, time_s=self.ticks*DT,
                                                  receiver=box, reason=reason)

    def contacts(self):
        touching = [set(), set()]
        floor, bumps = set(), set()
        table = False
        for c in self.sim.data.contact[:self.sim.data.ncon]:
            i, j = int(c.geom1), int(c.geom2)
            a, b = self.names[i], self.names[j]
            if j in self.ball_geom or b.startswith("gripper") or a.startswith("pot_"):
                i, j, a, b = j, i, b, a
            if i in self.ball_geom:
                ball = self.ball_geom[i]
                if b.startswith(("pot_", "marble")):
                    continue
                if j in self.box_geom:
                    if self.box_geom[j] == ball:
                        if b == f"receiver{ball}_base":
                            floor.add(ball)
                        continue
                    self.wrong_box(ball, self.box_geom[j], b)
            if a == "table_collision" and (b == "pot_base" or b.startswith("pot_body")):
                table = True
                continue
            if "table_collision" in (a, b) and (i in self.box_geom or j in self.box_geom):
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
        boxes = data.body_xpos[self.box]
        speeds = (boxes[:, 1] - self.previous_y) * (1000 / DT)
        self.previous_y = boxes[:, 1].copy()
        relative = balls[:, None, :] - boxes[None, :, :]  # [ball, receiver, xyz]
        in_pot = (np.abs(local[:, :2]) <= .060).all(axis=1)
        in_pot &= (local[:, 2] >= -.060) & (local[:, 2] <= .070)
        table, touching, grips, floor, bumps = self.contacts()
        height = p[2] - TABLE - .07 * np.abs(rot[2]).sum()
        tilt = math.degrees(math.acos(np.clip(rot[2, 2], -1, 1)))
        if table and tilt > 10:
            bumps.add("tilted pot / table_collision")
        row = dict(pot_x_mm=float(p[0]*1000), pot_y_mm=float(p[1]*1000), pot_z_mm=float(p[2]*1000),
                   height_mm=float(height*1000), tilt_deg=tilt, in_pot=int(in_pot.sum()),
                   a_touch=int(bool(touching[0])), b_touch=int(bool(touching[1])),
                   a_grasp=int(grips[0]), b_grasp=int(grips[1]), dual_grasp=int(all(grips)),
                   table=int(table), in_bin=0)
        for i, box in enumerate(boxes):
            x, y, z = relative[i, i]
            inside = (abs(x) + RADIUS <= HALF_X + SOFT and abs(y) + RADIUS <= HALF_Y + SOFT
                      and FLOOR + RADIUS - SOFT <= z <= BIN_H - RADIUS)
            row[f"inside_{i}"] = int(inside)
            row["in_bin"] += int(inside)
            row[f"speed_{i}"] = float(speeds[i])
            row[f"receiver_y_mm_{i}"] = float(box[1]*1000)
        return row, local, relative, floor, bumps

    def point(self, x, y, speed):
        return dict(tick=self.ticks, time_s=self.ticks*DT, dx_mm=float(x*1000), dy_mm=float(y*1000),
                    error_mm=math.hypot(x, y)*1000, receiver_v_mm_s=speed)

    def sample(self):
        self.step_sim()
        self.ticks += 1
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
                event["exit"] = dict(tick=self.ticks, time_s=self.ticks*DT, tilt_deg=row["tilt_deg"],
                                     dual_pour=bool(held and airborne and at_mouth and row["tilt_deg"] > 15))
            speed = row[f"speed_{i}"]
            for j, (x, y, z) in enumerate(relative[i]):
                if abs(x) > HALF_X or abs(y) > HALF_Y:
                    continue
                if j != i and FLOOR <= z <= BIN_H:
                    self.wrong_box(i, j, "inside")
                if j == i and event["entry"] is None and self.relative[i, i, 2] > BIN_H >= z:
                    event["entry"] = self.point(x, y, speed)
            if i in floor and event["floor"] is None:
                event["floor"] = self.point(*relative[i, i, :2], speed)
        self.local, self.relative, self.row = local, relative, row
        self.retain = self.retain + 1 if row["in_bin"] == len(BALLS) else 0
        self.best_retain = max(self.best_retain, self.retain)

    @staticmethod
    def landed(event):
        entry, floor = event["entry"], event["floor"]
        return bool(entry and floor and entry["tick"] < floor["tick"]
                    and min(abs(p["receiver_v_mm_s"]) for p in (entry, floor)) >= MIN_SPEED_MM_S - 1e-6)

    def measure(self, step):
        record = dict(step=step, **self.row, collision=int(self.window_bad > 0),
                      landed=0, retain_s=self.retain*DT)
        self.window_bad = 0
        for i, event in enumerate(self.events):
            landed = self.landed(event)
            record[f"exit_{i}"] = int(event["exit"] is not None)
            record[f"exit_s_{i}"] = event["exit"]["time_s"] if event["exit"] else None
            record[f"landed_{i}"] = int(landed)
            record[f"landed_s_{i}"] = event["floor"]["time_s"] if landed else None
            record[f"wrong_box_{i}"] = int(event["wrong_box"] is not None)
            record["landed"] += int(landed)
        return record

    def summary(self, rows):
        n = len(rows) - 1
        if self.ticks != n*25 or self.env.model_timestep != DT:
            raise ValueError("Expected 25 physics ticks of 2 ms per control step")
        exits = sorted((e["exit"]["tick"], i) for i, e in enumerate(self.events) if e["exit"])
        gaps = [b[0] - a[0] for a, b in zip(exits, exits[1:])]
        poured = sum(bool(e["exit"] and e["exit"]["dual_pour"] and e["entry"]
                          and e["exit"]["tick"] <= e["entry"]["tick"]) for e in self.events)
        last = rows[-1]
        seated = last["table"] and last["tilt_deg"] <= 5
        held = last["dual_grasp"] and last["height_mm"] > 10
        stable = len(self.tail) == self.tail.maxlen and np.all(np.ptp(self.tail, axis=0) <= [10, 10, 10, 5])
        checks = dict(complete=n == STEPS, poured=poured == len(BALLS),
                      separated=len(exits) == len(BALLS) and all(g >= MIN_GAP for g in gaps),
                      moving_landings=last["landed"] == len(BALLS),
                      no_wrong_box=not any(e["wrong_box"] for e in self.events),
                      retained_2s=self.retain >= 1000, no_collision=self.bad_ticks == 0,
                      pot_controlled=self.max_air_gap <= GRACE, pot_secure=bool((held or seated) and stable))
        return dict(success=all(checks.values()), checks=checks, steps=n, ticks=self.ticks, balls=self.events,
                    exit_order=[i for _, i in exits], exit_gaps_s=[g*DT for g in gaps],
                    min_exit_gap_s=min(gaps)*DT if gaps else None,
                    poured=poured, landed=last["landed"], final_in_bin=last["in_bin"],
                    terminal_retained_s=self.retain*DT, longest_retained_s=self.best_retain*DT,
                    max_tilt_deg=self.max_tilt, dual_grasp_s=self.dual_ticks*DT,
                    air_without_dual_ticks=self.air_loss, longest_air_gap_s=self.max_air_gap*DT,
                    collision_ticks=self.bad_ticks, collision_pairs=dict(self.bumps))
