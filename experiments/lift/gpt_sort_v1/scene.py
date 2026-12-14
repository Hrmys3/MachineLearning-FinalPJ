"""TwoArmLift with three free marbles and three independent motorised catch bins."""
import json
import random
from xml.etree.ElementTree import SubElement

import h5py
import numpy as np
from robosuite.environments.manipulation.two_arm_lift import TwoArmLift
from robosuite.utils.placement_samplers import UniformRandomSampler

SEED, H, STEPS = 20261213, 5, 360
TABLE, START, RADIUS = .8, -.125, .016
BALLS = ((0, -.040, ".97 .65 .04 1"), (0, 0., ".12 .78 1 1"), (0, .040, ".60 1 .16 1"))
ROLL = (.00015, .003, .007)
BIN_X, HALF_X, HALF_Y, BIN_H, FLOOR = .100, .075, .051, .080, .017
CENTERS = (-.14, 0., .14)
OMEGA = (.46, .47, .48)
AMPLITUDE, CROSS = .20, 9.55
VIEWS = ("carry_side", "carry_top", "robot0_eye_in_hand", "robot1_eye_in_hand")


def xyz(values):
    return " ".join(str(v) for v in values)


def rail(i, t):
    """Reference position and velocity in metres and seconds, independent of all objects."""
    phase = OMEGA[i] * (t-CROSS)
    return CENTERS[i] - AMPLITUDE*np.sin(phase), -AMPLITUDE*OMEGA[i]*np.cos(phase)


def receiver(world, i):
    prefix = f"receiver{i}"
    body = SubElement(world, "body", name=prefix, pos=xyz((BIN_X, rail(i, 0)[0], TABLE + .004)))
    SubElement(body, "joint", name=f"rail{i}", type="slide", axis="0 1 0", damping="0")
    SubElement(body, "inertial", mass="1", pos="0 0 .035", diaginertia=".002 .003 .004")
    color = BALLS[i][2].split()[:3]

    def box(label, pos, size, rgba):
        SubElement(body, "geom", type="box", name=prefix+"_"+label, size=xyz(size),
                   pos=xyz(pos), group="1", rgba=rgba, friction=".8 .001 .0001")

    wall = .005
    box("base", (0, 0, FLOOR/2), (HALF_X+wall, HALF_Y+wall, FLOOR/2), ".095 .16 .22 1")
    for j, sign in enumerate([-1, 1]):
        box(f"end{j}", (sign*(HALF_X+wall/2), 0, BIN_H/2), (wall/2, HALF_Y+wall, BIN_H/2),
            xyz(color+[".78"]))
        box(f"wall{j}", (0, sign*(HALF_Y+wall/2), BIN_H/2), (HALF_X, wall/2, BIN_H/2),
            xyz(color+[".58"]))


def decoration(world):
    paint = dict(group="1", contype="0", conaffinity="0", type="box")
    for side in [-1, 1]:
        SubElement(world, "geom", **paint, pos=xyz((BIN_X+side*.09, 0, TABLE+.0005)),
                   size=".004 .399 .0005", rgba=".085 .22 .31 1")
        for x in [0, 1]:
            p = [START, 0, TABLE+.00025]
            p[x] += side*.08
            size = [.082, .082, .00025]
            size[x] = .002
            SubElement(world, "geom", **paint, pos=xyz(p), size=xyz(size), rgba=".27 .57 .88 1")
    for y in range(-4, 5):
        SubElement(world, "geom", **paint, pos=xyz((BIN_X+.131, y*.08, TABLE+.0005)),
                   size=".014 .003 .0005", rgba=".08 .53 .60 1")


class ColorPour(TwoArmLift):
    def __init__(self, *, rolling, **kwargs):
        self.rolling = rolling
        super().__init__(**kwargs)

    def _load_model(self):
        super()._load_model()
        world = self.model.worldbody
        for i, (x, y, color) in enumerate(BALLS):
            body = SubElement(world, "body", name=f"marble{i}",
                              pos=xyz((START+x, y, TABLE+.011+RADIUS)))
            SubElement(body, "freejoint", name=f"marble{i}_free")
            SubElement(body, "geom", name=f"marble{i}_sphere", type="sphere", group="0",
                       size=str(RADIUS), rgba=color, density="1150", condim="6",
                       friction=xyz((.45, .001, self.rolling[i])), priority="1")
            SubElement(body, "geom", type="sphere", size=str(RADIUS), rgba=color,
                       group="1", contype="0", conaffinity="0", mass="0")
            receiver(world, i)
        decoration(world)
        SubElement(world, "camera", name=VIEWS[0], pos=".77 -1.05 1.55",
                   xyaxes="1 .73 0 -.73 1 2.94", fovy="35")
        SubElement(world, "camera", name=VIEWS[1], pos="0 0 1.89",
                   xyaxes="1 0 0 0 1 0", fovy="44")

    def _setup_references(self):
        super()._setup_references()
        self.rail_dofs = [self.sim.model.get_joint_qvel_addr(f"rail{i}") for i in range(3)]

    def _pre_action(self, action, policy_step=False):
        super()._pre_action(action, policy_step=policy_step)
        data = self.sim.data
        for i, dof in enumerate(self.rail_dofs):
            velocity = rail(i, data.time)[1]
            data.qfrc_applied[dof] = 170 * (velocity - data.qvel[dof])


def controller_spec():
    with h5py.File("data/lift/object_dev100_v1/box.hdf5") as source:
        return json.loads(source.attrs["env_args"])["env_kwargs"]["controller_configs"]


def create(uniform=False):
    np.random.seed(SEED)
    random.seed(SEED)
    placement = UniformRandomSampler(name="CarryStart", x_range=(START, START), y_range=(0, 0),
                                     rotation=np.pi, reference_pos=(0, 0, TABLE), z_offset=.0005,
                                     ensure_object_boundary_in_range=False)
    env = ColorPour(rolling=(ROLL[0],)*3 if uniform else ROLL, robots=["Panda", "Panda"], env_configuration="opposed",
                   controller_configs=controller_spec(), initialization_noise=None,
                   table_full_size=(.90, .90, .05), placement_initializer=placement,
                   use_camera_obs=False, use_object_obs=False, has_renderer=False,
                   has_offscreen_renderer=False, hard_reset=False, lite_physics=False,
                   control_freq=20, horizon=STEPS + H)
    assert env.action_dim == 14
    return env
