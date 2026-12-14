"""Level 4 extension to the native robosuite TwoArmLift scene."""
import json
import random
from xml.etree.ElementTree import SubElement

import h5py
import numpy as np
from robosuite.environments.manipulation.two_arm_lift import TwoArmLift
from robosuite.utils.placement_samplers import UniformRandomSampler

SEED, H, STEPS = 20261213, 5, 350
START, GOAL = -.125, .125
TABLE, WALL, HALF_WIDTH = .8, .08, .015
RADIUS = .016
BALLS = ((-.030, -.021, ".97 .65 .04 1"), (.030, -.021, ".12 .78 1 1"), (0, .029, ".60 1 .16 1"))
VIEWS = ("carry_side", "carry_top", "robot0_eye_in_hand", "robot1_eye_in_hand")


def xyz(values):
    return " ".join(str(v) for v in values)


class PotCarry(TwoArmLift):
    def _load_model(self):
        super()._load_model()
        world = self.model.worldbody
        # The barrier has one solid collision box. The floor and stripe markings are visual only.
        SubElement(world, "geom", name="hurdle", type="box", pos=xyz((0, 0, TABLE + WALL / 2)),
                   size=xyz((HALF_WIDTH, .245, WALL / 2)), rgba=".94 .32 .055 1", group="1")
        surface = dict(group="1", contype="0", conaffinity="0", type="box")
        for i in range(-5, 6):
            SubElement(world, "geom", **surface, pos=xyz((0, i*.044, TABLE + WALL + .00025)),
                       size=".015 .010 .00025", rgba=".99 .89 .43 1")
        for x, tint in ((START, ".35 .57 .88 1"), (GOAL, ".06 .83 .56 1")):
            for side in [-1, 1]:
                for axis in [0, 1]:
                    pos = [x, 0, TABLE + .00025]
                    pos[axis] += side*.080
                    size = [.082, .082, .00025]
                    size[axis] = .002
                    SubElement(world, "geom", **surface, pos=xyz(pos), size=xyz(size), rgba=tint)
        for i, (x, y, color) in enumerate(BALLS):
            body = SubElement(world, "body", name=f"marble{i}",
                              pos=xyz((START+x, y, TABLE+.011+RADIUS)))
            SubElement(body, "freejoint", name=f"marble{i}_free")
            SubElement(body, "geom", name=f"marble{i}_sphere", type="sphere", group="0",
                       size=str(RADIUS), rgba=color, density="1150", condim="6",
                       friction=".45 .001 .00015", priority="1")
            SubElement(body, "geom", type="sphere", size=str(RADIUS), rgba=color,
                       group="1", contype="0", conaffinity="0", mass="0")
        # +X is to the right in both external views.
        SubElement(world, "camera", name=VIEWS[0], pos=".56 -1.10 1.50",
                   xyaxes="1 .509 0 -.509 1 2.59", fovy="39")
        SubElement(world, "camera", name=VIEWS[1], pos="0 0 1.89", xyaxes="1 0 0 0 1 0", fovy="40")


def controller_spec():
    with h5py.File("data/lift/object_dev100_v1/box.hdf5") as source:
        return json.loads(source.attrs["env_args"])["env_kwargs"]["controller_configs"]


def create():
    np.random.seed(SEED)
    random.seed(SEED)
    placement = UniformRandomSampler(name="CarryStart", x_range=(START, START), y_range=(0, 0),
                                     rotation=np.pi, reference_pos=(0, 0, TABLE), z_offset=.0005,
                                     ensure_object_boundary_in_range=False)
    env = PotCarry(robots=["Panda", "Panda"], env_configuration="opposed",
                   controller_configs=controller_spec(), initialization_noise=None,
                   table_full_size=(.90, .90, .05), placement_initializer=placement,
                   use_camera_obs=False, use_object_obs=False, has_renderer=False,
                   has_offscreen_renderer=False, hard_reset=False, lite_physics=False,
                   control_freq=20, horizon=STEPS + H)
    assert env.action_dim == 14
    return env
