"""Independent instrumentation. Nothing here supplies policy inputs."""
import math
from collections import Counter

import numpy as np

from scene import BALLS, GOAL, HALF_WIDTH, RADIUS, START, STEPS, TABLE, WALL


class Metrics:
    def __init__(self, env):
        self.env = env
        self.sim = env.sim
        self.step_sim = self.sim.step
        self.sim.step = self.sample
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
        self.max_travel = np.zeros(len(BALLS))
        self.initial_local = self.geometry()[3]
        self.since = self.longest = self.terminal = self.ticks = 0
        self.best_height = self.max_tilt = self.max_dx = 0.
        self.min_count = len(BALLS)
        self.min_gap = None
        self.bumps = Counter()
        self.bad_ticks = self.window_bumps = self.high_steps = 0
        self.first_high = self.first_cross = None
        self.dual_ticks = self.dual_best = 0
        self.air_loss_ticks = 0

    def geometry(self):
        data = self.sim.data
        p = data.body_xpos[self.env.pot_body_id]
        rot = data.body_xmat[self.env.pot_body_id].reshape(3, 3)
        # The pot body is a 140 mm cube. The lowest corner matters when tilted.
        height = p[2] - TABLE - .07 * np.abs(rot[2]).sum()
        tilt = math.degrees(math.acos(max(-1., min(1., rot[2, 2]))))
        local = (data.body_xpos[self.marble] - p) @ rot
        return p, height, tilt, local

    def contacts(self):
        touching = [set(), set()]
        table = False
        unexpected = set()
        for c in self.sim.data.contact[:self.sim.data.ncon]:
            i, j = c.geom1, c.geom2
            a, b = self.names[i], self.names[j]
            if a.startswith("pot_") or (b.startswith("marble") and not a.startswith("marble")):
                a, b, i, j = b, a, j, i
            if a == "table_collision" and (b == "pot_base" or b.startswith("pot_body")):
                table = True
            elif a.startswith("marble") and b.startswith(("pot_", "marble")):
                continue
            elif a.startswith(("gripper0_", "gripper1_")):
                arm = int(a[7])
                if j in self.handles[arm] and any(i in side for side in self.fingers[arm]):
                    touching[arm].add(i)
                else:
                    unexpected.add(" / ".join(sorted((a, b))))
            else:
                unexpected.add(" / ".join(sorted((a, b))))
        grips = [all(side & t for side in hand) for t, hand in zip(touching, self.fingers)]
        return table, touching, grips, unexpected

    def read(self):
        p, h, tilt, local = self.geometry()
        table, touches, grips, bumps = self.contacts()
        # Require each centre inside the cavity and the entire sphere below the rim.
        inside = (np.max(np.abs(local[:, :2]), axis=1) <= .060)
        inside &= (local[:, 2] >= -.060) & (local[:, 2] <= .070 - RADIUS)
        count = int(sum(inside))
        err = math.hypot(p[0] - GOAL, p[1])
        high = h >= .10 and tilt <= 5 and count == 3 and all(grips) and not bumps
        placed = table and not any(touches) and not bumps and err <= .01 and count == 3 and tilt <= 5
        row = dict(height_mm=float(h * 1000), tilt_deg=tilt, balls_inside=count,
                   goal_error_mm=err*1000, dx_mm=float((p[0]-START)*1000), y_mm=float(p[1]*1000),
                   a_grasp=int(grips[0]), b_grasp=int(grips[1]), table=int(table),
                   high=int(high), placed=int(placed))
        return row, local, bumps

    def sample(self):
        self.step_sim()
        self.ticks += 1
        r, local, bumps = self.read()
        self.bumps.update(bumps)
        self.bad_ticks += bool(bumps)
        self.window_bumps += bool(bumps)
        self.max_travel = np.maximum(self.max_travel, np.linalg.norm(local-self.initial_local, axis=1))
        self.max_tilt = max(self.max_tilt, r["tilt_deg"])
        self.min_count = min(self.min_count, r["balls_inside"])
        self.best_height = max(self.best_height, r["height_mm"])
        self.since = self.since + 1 if r["high"] else 0
        if self.since and self.first_high is None:
            self.first_high = self.ticks
        self.longest = max(self.longest, self.since)
        self.terminal = self.terminal + 1 if r["placed"] else 0
        dual = r["a_grasp"] and r["b_grasp"]
        self.dual_ticks = self.dual_ticks + 1 if dual else 0
        self.dual_best = max(self.dual_best, self.dual_ticks)
        if r["height_mm"] > 10 and not dual:
            self.air_loss_ticks += 1
        if r["high"]:
            self.max_dx = max(self.max_dx, r["dx_mm"])
        # Conservative vertical margin in a band wider than the pot footprint.
        x = START + r["dx_mm"] / 1000
        if abs(x) <= HALF_WIDTH + .085:
            gap = r["height_mm"] - WALL * 1000
            self.min_gap = gap if self.min_gap is None else min(self.min_gap, gap)
        if x >= 0 and abs(r["y_mm"]) < 150 and r["high"] and self.first_cross is None:
            self.first_cross = self.ticks

    def measure(self, step):
        row, local, _ = self.read()
        self.high_steps = self.high_steps + 1 if row["high"] else 0
        record = dict(step=step, **row, high_streak=self.high_steps,
                      collision=int(self.window_bumps > 0), native_success=int(self.env._check_success()))
        self.window_bumps = 0
        for i, ball in enumerate(local):
            for axis, value in zip("xyz", ball):
                record[f"ball{i}_{axis}_mm"] = float(1000 * value)
        return record

    def summary(self, rows):
        n = len(rows)-1
        assert self.ticks == n*25 and self.env.model_timestep == .002
        checks = dict(complete=n == STEPS, high_5s=self.longest >= 2500, level=self.max_tilt <= 5,
                      three_balls=self.min_count == 3, carried_20cm=self.max_dx >= 200,
                      over_hurdle=self.first_cross is not None and self.min_gap is not None and self.min_gap > 0,
                      no_collision=self.bad_ticks == 0, placed_2s=self.terminal >= 1000)
        return dict(success=all(checks.values()), checks=checks, steps=n, ticks=self.ticks,
                    first_native_step=next((r["step"] for r in rows if r["native_success"]), None),
                    first_high_tick=self.first_high, first_cross_tick=self.first_cross,
                    max_height_mm=self.best_height, max_tilt_deg=self.max_tilt, high_s=self.longest*.002,
                    max_dx_high_mm=self.max_dx, min_gap_mm=self.min_gap, min_balls=self.min_count,
                    ball_max_relative_motion_mm=(self.max_travel*1000).tolist(),
                    terminal_placed_s=self.terminal*.002, final_error_mm=rows[-1]["goal_error_mm"],
                    longest_dual_s=self.dual_best*.002, air_without_dual_ticks=self.air_loss_ticks,
                    collision_ticks=self.bad_ticks, collision_pairs=dict(self.bumps))
