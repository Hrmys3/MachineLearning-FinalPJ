"""Offline scoring at 2 ms resolution. No object poses are returned to the controller."""
from collections import Counter

import numpy as np

from scene import TABLE, HALF, HALF_X, HALF_Y, FLOOR, BIN_H, STEPS


DT = .002
SOFT = .002  # Allow contact penetration at the side walls and floor.
MIN_SPEED_MM_S = 40.
COLORS = ("yellow", "blue", "green")


class Metrics:
    def __init__(self, env):
        self.sim = env.sim
        self.dt = env.model_timestep
        model = self.sim.model
        self.names = [model.geom_id2name(i) or "" for i in range(model.ngeom)]
        parts = env.robots[0].gripper["right"].important_geoms
        self.finger = {model.geom_name2id(g): side for side in ("left_finger", "right_finger")
                       for g in parts[side]}
        ids = range(len(COLORS))
        self.blocks = [model.body_name2id(f"block{i}") for i in ids]
        self.boxes = [model.body_name2id(f"receiver{i}") for i in ids]
        self.block_geom = {model.geom_name2id(f"block{i}_box"): i for i in ids}
        self.box_geom = {j: i for i in ids for j, name in enumerate(self.names)
                         if name.startswith(f"receiver{i}_")}
        self.events = [dict(color=color, lift=None, release=None, entry=None, floor=None,
                            wrong_box=None, returns=0, recoveries=0, attempts=[]) for color in COLORS]
        self.active = [False] * len(COLORS)
        self.bumps = Counter()
        self.ticks = self.bad_ticks = self.window_bad = self.retain = self.best_retain = 0
        data = self.sim.data
        self.prev_x = data.body_xpos[self.boxes, 0].copy()
        self.prev_z = data.body_xpos[self.blocks, 2] - data.body_xpos[self.boxes, 2]
        self.row = self.read()
        self.step_sim = self.sim.step
        self.sim.step = self.sample

    def wrong_box(self, i, j, reason):
        if self.events[i]["wrong_box"] is None:
            self.events[i]["wrong_box"] = dict(tick=self.ticks, time_s=self.ticks*DT,
                                               receiver=j, reason=reason)

    def contacts(self):
        fingers = [set() for _ in COLORS]
        table, floor, bumps = set(), set(), set()
        data = self.sim.data
        for c in data.contact[:data.ncon]:
            a, b = int(c.geom1), int(c.geom2)
            if b in self.block_geom:
                a, b = b, a
            if a in self.block_geom:
                i = self.block_geom[a]
                if b in self.finger:
                    fingers[i].add(self.finger[b])
                    continue
                if self.names[b] == "table_collision":
                    table.add(i)
                    continue
                if b in self.box_geom:
                    j = self.box_geom[b]
                    if i == j:
                        if self.names[b] == f"receiver{i}_base":
                            floor.add(i)
                        continue
                    self.wrong_box(i, j, self.names[b])
            bumps.add(" / ".join(sorted((self.names[a], self.names[b]))))
        self.bumps.update(bumps)
        self.bad_ticks += bool(bumps)
        self.window_bad += bool(bumps)
        return fingers, table, floor

    def track(self, i, speed, grip, on_table, above, crossing, on_floor):
        event = self.events[i]
        now = dict(tick=self.ticks, time_s=self.ticks*DT, receiver_v_mm_s=speed)
        if event["entry"] is None:
            # Returning to the table invalidates the current lift, not the whole trial.
            if on_table and self.active[i]:
                event["returns"] += 1
                event["attempts"][-1]["return_s"] = self.ticks*DT
                self.active[i] = False
            if not on_table and not self.active[i] and grip == 2 and above:
                self.active[i] = True
                if event["lift"] is None:
                    event["lift"] = now
                else:
                    event["recoveries"] += 1
                event["attempts"].append(dict(lift_s=self.ticks*DT, return_s=None))
            if grip or not self.active[i]:
                event["release"] = None
            elif event["release"] is None:
                event["release"] = now
            if crossing:
                event["entry"] = dict(**now, released=event["release"] is not None)
        if event["floor"] is None:
            if event["entry"] and grip:
                event["entry"]["released"] = False
            if on_floor:
                event["floor"] = now

    @staticmethod
    def landed(event):
        entry, floor = event["entry"], event["floor"]
        return bool(entry and entry["released"] and floor and entry["tick"] < floor["tick"]
                    and min(abs(p["receiver_v_mm_s"]) for p in (entry, floor)) >= MIN_SPEED_MM_S - 1e-6)

    def read(self):
        data = self.sim.data
        blocks, boxes = data.body_xpos[self.blocks], data.body_xpos[self.boxes]
        speeds = (boxes[:, 0] - self.prev_x) * (1000 / DT)
        self.prev_x = boxes[:, 0].copy()
        relative = blocks[:, None, :] - boxes[None, :, :]
        # Maximal coordinate of all eight rotated corners in the fixed axes of each bin.
        extents = HALF * np.abs(data.body_xmat[self.blocks].reshape(-1, 3, 3)).sum(axis=2)
        fingers, table, floor = self.contacts()
        row = dict(in_bin=0, lifted=0, landed=0)
        for i, event in enumerate(self.events):
            for j, (x, y, z) in enumerate(relative[i]):
                if j != i and abs(x) <= HALF_X and abs(y) <= HALF_Y and FLOOR <= z <= BIN_H:
                    self.wrong_box(i, j, "inside")
            x, y, z = relative[i, i]
            hx, hy, hz = extents[i]
            inside = (abs(x)+hx <= HALF_X+SOFT and abs(y)+hy <= HALF_Y+SOFT
                      and z-hz >= FLOOR-SOFT and z+hz <= BIN_H)
            crossing = self.prev_z[i] > BIN_H >= z and abs(x) <= HALF_X and abs(y) <= HALF_Y
            self.prev_z[i] = z
            speed = float(speeds[i])
            grip = len(fingers[i])
            if self.ticks:
                self.track(i, speed, grip, i in table, blocks[i, 2] > TABLE+HALF+.040, crossing, i in floor)
            landed = self.landed(event)
            row[f"speed_{i}"] = speed
            row[f"touch_{i}"] = int(grip > 0)
            row[f"grasp_{i}"] = int(grip == 2)
            row[f"inside_{i}"] = int(inside)
            row[f"lifted_{i}"] = int(event["lift"] is not None)
            row[f"lifted_s_{i}"] = event["lift"]["time_s"] if event["lift"] else None
            row[f"landed_{i}"] = int(landed)
            row[f"landed_s_{i}"] = event["floor"]["time_s"] if landed else None
            row[f"wrong_box_{i}"] = int(event["wrong_box"] is not None)
            row[f"returns_{i}"] = event["returns"]
            row["in_bin"] += int(inside)
            row["lifted"] += row[f"lifted_{i}"]
            row["landed"] += int(landed)
        return row

    def sample(self):
        self.step_sim()
        self.ticks += 1
        self.row = self.read()
        self.retain = self.retain + 1 if self.row["in_bin"] == len(COLORS) else 0
        self.best_retain = max(self.best_retain, self.retain)

    def measure(self, step):
        record = dict(step=step, **self.row, collision=int(self.window_bad > 0), retain_s=self.retain*DT)
        self.window_bad = 0
        return record

    def summary(self, rows):
        n = len(rows) - 1
        if self.ticks != n*25 or self.dt != DT:
            raise ValueError("Expected 25 physics ticks of 2 ms per control step")
        last = rows[-1]
        checks = dict(complete=n == STEPS, lifted=last["lifted"] == len(COLORS),
                      released_entries=all(e["entry"] and e["entry"]["released"] for e in self.events),
                      moving_landings=last["landed"] == len(COLORS),
                      no_wrong_box=not any(e["wrong_box"] for e in self.events),
                      retained_2s=self.retain >= 1000, no_collision=self.bad_ticks == 0,
                      gripper_free=not any(last[f"touch_{i}"] for i in range(len(COLORS))))
        return dict(success=all(checks.values()), checks=checks, steps=n, ticks=self.ticks, blocks=self.events,
                    lifted=last["lifted"], landed=last["landed"], final_in_bin=last["in_bin"],
                    returns=sum(e["returns"] for e in self.events),
                    recoveries=sum(e["recoveries"] for e in self.events),
                    terminal_retained_s=self.retain*DT, longest_retained_s=self.best_retain*DT,
                    collision_ticks=self.bad_ticks, collision_pairs=dict(self.bumps))
