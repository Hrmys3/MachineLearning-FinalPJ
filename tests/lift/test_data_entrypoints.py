"""Lift 数据入口的导入行为与已有文件保护。"""

from contextlib import chdir
import hashlib
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import h5py
import numpy as np
import yaml

from mlpj.common import paths
from mlpj.lift.config import load_config
from mlpj.lift.data import (
    cache_lift_data,
    inspect_lift_dataset,
    prepare_object_lift_states,
    prepare_random_lift_states,
    replay_lift_source,
)


class DataEntrypointTests(unittest.TestCase):
    def test_import_does_not_run_commands(self):
        source = paths.PROJECT_ROOT / "src/mlpj/lift/data"
        with TemporaryDirectory() as tmp, chdir(tmp):
            root = Path(tmp) / "project"
            root.mkdir()
            with patch.object(paths, "PROJECT_ROOT", root), patch.object(sys, "argv", ["app", "--other"]):
                for name in (
                    "prepare_lift_splits", "cache_lift_data", "inspect_lift_dataset",
                    "prepare_random_lift_states", "prepare_object_lift_states", "replay_lift_source",
                ):
                    with self.subTest(module=name):
                        module = runpy.run_path(str(source / f"{name}.py"))
                        self.assertTrue(callable(module["main"]))
                        self.assertEqual(Path.cwd(), Path(tmp))
                        self.assertEqual(list(root.iterdir()), [])

    def test_preview_rejects_existing_directory_before_reading_data(self):
        with TemporaryDirectory() as tmp, patch.object(paths, "PROJECT_ROOT", Path(tmp)):
            (Path(tmp) / "preview").mkdir()
            with patch.object(sys, "argv", ["inspect", "--output", "preview"]):
                with self.assertRaises(FileExistsError):
                    inspect_lift_dataset.main()

    def test_cache_reuse_checks_actions_without_rewriting(self):
        rows = [
            {"frame_index": i, "task_index": 0, "observation.state": [0.] * 9, "action": [i] * 7}
            for i in (1, 0)
        ]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "episode_0003.hdf5"
            with h5py.File(path, "x") as f:
                f.attrs["episode_index"] = 3
                f.create_dataset("state", shape=(2, 9), dtype=np.float32)
                f.create_dataset("action", data=[[0.] * 7, [1.] * 7], dtype=np.float32)
                for camera in ("agentview", "robot0_eye_in_hand"):
                    f.create_dataset(f"images/{camera}", shape=(2, 256, 256, 3), dtype=np.uint8)
            original = path.read_bytes()
            meta = {"episode_index": 3, "length": 2}
            cache_lift_data.cache_episode(root, root, {}, meta, rows)
            rows[0]["action"][0] = 2
            with self.assertRaisesRegex(ValueError, "action"):
                cache_lift_data.cache_episode(root, root, {}, meta, rows)
            self.assertEqual(path.read_bytes(), original)

    def test_reuse_relative_set_from_another_directory(self):
        config = load_config(paths.PROJECT_ROOT / "configs/lift/default.yaml")
        config["random_set"].update(path="states.hdf5", count=2, seed=13)
        with TemporaryDirectory() as tmp, chdir(tmp):
            root = Path(tmp) / "project"
            root.mkdir()
            (root / "config.yaml").write_text(yaml.safe_dump(config))
            states = root / "states.hdf5"
            with h5py.File(states, "x") as f:
                f["states"] = np.zeros((2, 32))
                f.attrs["generation_seed"] = 13
            manifest = states.with_suffix(".json")
            manifest.write_text(json.dumps({
                "count": 2, "seed": 13, "sha256": hashlib.sha256(states.read_bytes()).hexdigest(),
            }))
            args = ["prepare", "--config", "config.yaml", "--reuse-existing"]
            with patch.object(paths, "PROJECT_ROOT", root), patch.object(sys, "argv", args):
                prepare_random_lift_states.main()
                self.assertEqual(Path.cwd(), Path(tmp))
                states.unlink()
                with self.assertRaises(FileNotFoundError):
                    prepare_random_lift_states.main()
                self.assertFalse(states.exists())

    def test_object_and_replay_outputs_are_protected_before_loading_inputs(self):
        with TemporaryDirectory() as tmp, chdir(tmp):
            root = Path(tmp) / "project"
            root.mkdir()
            (root / "objects").mkdir()
            (root / "replay.json").write_text("original")
            for module, name in ((prepare_object_lift_states, "objects"), (replay_lift_source, "replay.json")):
                with self.subTest(output=name), patch.object(paths, "PROJECT_ROOT", root), \
                        patch.object(sys, "argv", ["command", "--output", name]):
                    with self.assertRaises(FileExistsError):
                        module.main()
                    self.assertEqual(Path.cwd(), Path(tmp))
            self.assertEqual((root / "replay.json").read_text(), "original")

    def test_replay_compares_qpos_before_each_action(self):
        # 时间和速度故意不同，只有中间一步成功，末步已经失去高度。
        env = Mock(robots=[Mock()])
        env.sim.model.nq = 1
        states = np.array([[0., 1., 0.], [1., 4., 0.], [2., 8., 0.]])
        env.sim.get_state.side_effect = lambda: states[env.step.call_count]
        env._check_success.side_effect = lambda: env.step.call_count == 1
        with h5py.File("demo.hdf5", "w", driver="core", backing_store=False) as demo:
            demo.attrs["model_file"] = "<mujoco/>"
            demo["states"] = [[10., 1., 10.], [20., 3., 20.]]
            demo["actions"] = np.zeros((2, 7))
            result = replay_lift_source.replay_demo(env, "demo_0", demo)
        self.assertEqual(env.step.call_count, 2)
        self.assertEqual(result, {
            "demo": "demo_0", "steps": 2, "success_any": True,
            "success_final": False, "max_qpos_error": 1.0,
        })
