"""相机几何与接触隔离回归，无策略、无需图形后端。"""
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from mlpj.pusht import mj_cameras as cam
from mlpj.pusht.act_data import ACT_CAMERA_NAMES


class CameraTests(unittest.TestCase):
    def test_project_right_up_behind(self):
        self.assertEqual(cam.CAMERAS, ACT_CAMERA_NAMES)
        for key in cam.CAMERAS:
            k = cam.intrinsic(key)
            points = np.array([[0., 0., -1.], [.1, .1, -1.], [0., 0., 1.]])
            uv, depth = cam.project(points, np.eye(4), k)
            np.testing.assert_allclose(uv[0], [320, 240])
            np.testing.assert_allclose(uv[1], [320 + .1*k[0, 0], 240 - .1*k[1, 1]])
            self.assertLess(depth[-1], 0)
            self.assertTrue(np.isnan(uv[-1]).all())

    def test_mjcf(self):
        root = ET.Element("mujoco")
        world = ET.SubElement(root, "worldbody")
        for key in ("Llink6", "Rlink6"):
            ET.SubElement(world, "body", name=key)
        cam.add_cameras(root, world, texture=None)
        for name in cam.CAMERAS:
            mount = cam.MOUNTS[name]
            parent = world if mount is None else world.find(f"body[@name='{mount}']")
            element = parent.find(f"camera[@name='{name}']")
            self.assertIsNotNone(element)
            fy = 240. / np.tan(np.radians(float(element.get("fovy")) / 2))
            self.assertAlmostEqual(fy, cam.FOCAL[name])
        for geom in world.iter("geom"):
            for key in ("mass", "contype", "conaffinity"):
                self.assertEqual(geom.get(key), "0")

    @unittest.skipUnless((Path(__file__).resolve().parents[2] / cam.WOOD).exists(),
                         "需要本地 X5 网格和官方木纹")
    def test_visuals_do_not_move_bodies(self):
        from mlpj.pusht.mj_env import PushTEnv
        plain = PushTEnv(5, cameras=False)
        visual = PushTEnv(5, cameras=True)
        for arm in ("L", "R"):
            for index in (6, 7, 8):
                key = arm + "link" + str(index)
                np.testing.assert_array_equal(plain.data.body(key).xpos,
                                              visual.data.body(key).xpos)
        action = np.zeros(14)
        for turn in range(20):
            action[0] = turn * .003
            action[7] = -action[0]
            action[[6, 13]] = min(turn / 10., 1.)
            np.testing.assert_allclose(plain.step(action), visual.step(action), atol=1e-10, rtol=0)


if __name__ == "__main__":
    unittest.main()
