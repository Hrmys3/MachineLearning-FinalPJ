"""Randomized picking table, three independent motorized trays, calibrated overhead RGB."""
import json
import random
from xml.etree.ElementTree import SubElement

import h5py
import numpy as np
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.tasks import ManipulationTask

TABLE, HALF, STEPS = .8, .020, 540
HALF_X, HALF_Y, FLOOR, BIN_H = .068, .063, .014, .072
COLORS = ((1., .68, .015), (.015, .44, 1.), (.08, .88, .18))
CONTROL_FILE = "data/lift/object_dev100_v1/box.hdf5"


def layout(seed):
    rng = np.random.default_rng(seed)
    blocks = np.column_stack((rng.uniform(-.156, -.065, 3),
                              np.array([-.158, 0., .158])+rng.uniform(-.030, .030, 3)))
    rng.shuffle(blocks)
    lanes = rng.permutation([-.168, 0., .168])
    return dict(blocks=blocks.tolist(), lanes=lanes.tolist(),
                phase=rng.uniform(0., 2*np.pi, 3).tolist(), omega=rng.uniform(1.27, 1.58, 3).tolist(),
                center=.092, amplitude=.063)


def xyz(v):
    return " ".join(map(str, v))


def add_cube(world, i, xy):
    name = f"block{i}"
    body = SubElement(world, "body", name=name, pos=xyz((*xy, TABLE+HALF+.0005)))
    SubElement(body, "freejoint", name=name+"_free")
    mass = 650*(2*HALF)**3
    SubElement(body, "inertial", mass=str(mass), pos="0 0 0", diaginertia=xyz([mass*(2*HALF)**2/6]*3))
    SubElement(body, "geom", name=name+"_box", type="box", size=xyz([HALF]*3), group="1",
               rgba=xyz((*COLORS[i], 1)), density="650", friction="1.1 .005 .0001")


def add_bin(world, i, p):
    name = f"receiver{i}"
    x = p["center"] + p["amplitude"]*np.sin(p["phase"][i])
    body = SubElement(world, "body", name=name, pos=xyz((x, p["lanes"][i], TABLE+.004)))
    SubElement(body, "joint", type="slide", name=f"rail{i}", axis="1 0 0", damping="0")
    SubElement(body, "inertial", mass="1", pos="0 0 .03", diaginertia=".002 .003 .004")

    def box(tag, center, size, color):
        SubElement(body, "geom", type="box", name=name+"_"+tag, size=xyz(size),
                   pos=xyz(center), group="1", rgba=xyz((*color, 1.)))

    # A saturated colour plate on the outer end of each tray is visible from above.
    rim = [.25 + .18*v for v in COLORS[i]]
    box("base", (.007, 0, FLOOR/2), (HALF_X+.013, HALF_Y+.006, FLOOR/2), (.11, .13, .16))
    for j, sign in enumerate([-1, 1]):
        box(f"side{j}", (0, sign*(HALF_Y+.003), BIN_H/2), (HALF_X, .003, BIN_H/2), rim)
    box("back", (-HALF_X-.003, 0, BIN_H/2), (.003, HALF_Y+.006, BIN_H/2), rim)
    box("front", (HALF_X+.010, 0, BIN_H/2), (.010, HALF_Y+.006, BIN_H/2), COLORS[i])


class VisualSort(ManipulationEnv):
    def __init__(self, params, **kwargs):
        self.params = params
        super().__init__(**kwargs)

    def _load_model(self):
        super()._load_model()
        robot = self.robots[0].robot_model
        robot.set_base_xpos(robot.base_xpos_offset["table"](.80))
        arena = TableArena(table_full_size=(.8, .8, .05), table_offset=(0, 0, TABLE))
        arena.set_origin([0, 0, 0])
        self.model = ManipulationTask(mujoco_arena=arena, mujoco_robots=[robot], mujoco_objects=[])
        world = self.model.worldbody
        SubElement(world, "camera", name="overhead", pos="0 0 1.83", xyaxes="1 0 0 0 1 0",
                   orthographic="true", fovy=".80")
        for i in range(3):
            add_cube(world, i, self.params["blocks"][i])
            add_bin(world, i, self.params)
            for sign in (-1, 1):
                SubElement(world, "geom", type="box", group="1", contype="0", conaffinity="0",
                           pos=xyz((.10, self.params["lanes"][i]+.052*sign, TABLE+.0005)),
                           size=".152 .003 .0005", rgba=".18 .21 .23 1")

    def _setup_references(self):
        super()._setup_references()
        self.rails = [self.sim.model.get_joint_qvel_addr(f"rail{i}") for i in range(3)]

    def _pre_action(self, action, policy_step=False):
        super()._pre_action(action, policy_step=policy_step)
        data, p = self.sim.data, self.params
        for i, dof in enumerate(self.rails):
            w = p["omega"][i]
            v = p["amplitude"]*w*np.cos(p["phase"][i]+w*data.time)
            data.qfrc_applied[dof] = 170*(v-data.qvel[dof])

    def reward(self, action=None):
        return 0.


def controller_spec():
    with h5py.File(CONTROL_FILE) as f:
        return json.loads(f.attrs["env_args"])["env_kwargs"]["controller_configs"]


def create(seed):
    np.random.seed(seed)
    random.seed(seed)
    return VisualSort(layout(seed), robots="Panda", controller_configs=controller_spec(),
                      initialization_noise=None, use_camera_obs=False,
                      has_renderer=False, has_offscreen_renderer=False, hard_reset=False,
                      lite_physics=False, control_freq=20, horizon=STEPS+10)
