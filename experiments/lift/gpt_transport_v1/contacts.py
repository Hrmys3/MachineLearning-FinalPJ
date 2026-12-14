"""Record inclusive physics-tick ranges during a verified TwoArmTransport replay."""


class Contacts:
    def __init__(self, env):
        self.env = env
        self.sim_step = env.sim.step
        model = env.sim.model
        self.names = [model.geom_id2name(i) or model.body_id2name(model.geom_bodyid[i]) or ""
                      for i in range(model.ngeom)]
        self.pads = []
        for robot in env.robots:
            groups = robot.gripper["right"].important_geoms
            self.pads.append([{model.geom_name2id(g) for g in groups[side]}
                              for side in ("left_fingerpad", "right_fingerpad")])
        self.payload = set(env.transport.payload_geom_ids)
        self.tick = 0
        self.intervals = {}

    def record(self, event):
        intervals = self.intervals.setdefault(event, [])
        if not intervals or intervals[-1][1] < self.tick - 1:
            intervals.append([self.tick, self.tick])
        else:
            intervals[-1][1] = self.tick

    def step(self):
        self.sim_step()
        self.tick += 1
        data = self.env.sim.data
        touching_tool = set()
        for c in data.contact[:data.ncon]:
            a, b = c.geom1, c.geom2
            if a in self.payload:
                touching_tool.add(b)
            if b in self.payload:
                touching_tool.add(a)
            pair = sorted((self.names[a], self.names[b]))
            if any(name.startswith(("gripper", "robot")) for name in pair):
                self.record(" / ".join(pair))
        # A pad is a subset of the finger collision geometry used in steps.csv.
        a, b = [all(pad & touching_tool for pad in hand) for hand in self.pads]
        if a:
            self.record("a_pads_on_tool")
        if b:
            self.record("b_pads_on_tool")
        if a and b:
            self.record("both_pads_on_tool")
        if self.env._check_success():
            self.record("native_success")

    def report(self, steps):
        expected = steps * int(self.env.control_timestep / self.env.model_timestep)
        if self.tick != expected:
            raise ValueError(f"Expected {expected} physics ticks, observed {self.tick}")
        return dict(substeps=self.tick, timestep_s=self.env.model_timestep,
                    inclusive_intervals=self.intervals)
