"""只测试 Push-T 命令计划与本机依赖检查，使用临时场景路径。"""
from contextlib import redirect_stdout, redirect_stderr
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import yaml

from scripts.pusht.checks.check_environment import check_assets, check_patch
from scripts.pusht.tools.run_experiment import main
from mlpj.common.preflight import checkout_head


class TestPushTExperiment(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = ["--output", str(self.root / "new"), "--budget", "train20",
                     "--updates", "10000", "--val-every", "500", "--sim-index", "1",
                     "--sim-gpu", "GPU-B", "--policy-gpu", "GPU-A", "--train-python", "train/bin/python",
                     "--sim-python", "sim/bin/python", "--policy-python", "policy/bin/python"]

    def test_separate_interpreters_and_no_final_layouts(self):
        with patch("mlpj.common.experiment.subprocess.run") as run, redirect_stdout(io.StringIO()):
            run.return_value.returncode = 0
            self.assertEqual(main(self.args), 0)
        commands = [call.args[0] for call in run.call_args_list]
        self.assertEqual([cmd[0] for cmd in commands],
                         [role + "/bin/python" for role in ("train", "policy", "sim", "train", "sim")])
        self.assertIn("eval_act_development.py", commands[-1][1])
        self.assertNotIn("--layouts", commands[-1])
        self.assertIn(str(self.root / "new/train"), commands[-1])
        self.assertNotIn("eval_act_final", str(commands))
        for cmd in commands[-2:]:
            self.assertEqual(cmd[cmd.index("--decoder-output-layer") + 1], "-1")

    def test_first_layer_overrides_both_steps(self):
        with patch("mlpj.common.experiment.subprocess.run") as run, redirect_stdout(io.StringIO()):
            run.return_value.returncode = 0
            self.assertEqual(main(self.args + ["--decoder-output-layer", "0"]), 0)
        for call in run.call_args_list[-2:]:
            cmd = call.args[0]
            self.assertEqual(cmd[cmd.index("--decoder-output-layer") + 1], "0")

    def test_invalid_plan_rejected_before_output(self):
        for invalid in (["--decoder-output-layer", "1"], ["--sim-gpu", "GPU-A"], ["--sim-index", "-1"], ["--updates", "0"],
                        ["--execution-horizon", "51"], ["--isolate-cuda"]):
            with self.subTest(invalid=invalid), self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                main(self.args + invalid)
        self.assertFalse((self.root / "new").exists())

    def test_sim_paths_and_moved_planner(self):
        report = Mock()
        for name in ("Robots/x5/ARX.usd", "Robots/x5/X5A.urdf",
                     "Room/Simple_Room_nolight/simple_room_nolight.usd",
                     "Object/RoboDojo/Geometry/camera_stand/00000/object.usd",
                     "Object/RoboDojo/Rigid/t/00000/object.usdz",
                     "Object/RoboDojo/Geometry/t_cushion/00000/object.usdz",
                     *(f"Eval_Layout/RoboDojo/arx_x5/0/push_T_{i}.json" for i in range(10))):
            path = self.root / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.touch()
        robot = self.root / "Robots/x5"
        paths = {"asset_root_path": str(robot), "urdf_path": str(robot / "X5A.urdf")}
        for expected in (True, False):
            (robot / "curobo.yml").write_text(yaml.safe_dump({"robot_cfg": {"kinematics": paths}}))
            report.reset_mock()
            check_assets(report, self.root, "development")
            self.assertEqual(all(call.args[0] for call in report.check.call_args_list), expected)
            paths["asset_root_path"] = str(self.root / "old")
        check_assets(report, self.root, "final_test")
        self.assertFalse(report.check.call_args_list[-2].args[0])

    def test_patch_checks_only_use_check_mode(self):
        import subprocess
        report = Mock()
        with patch("scripts.pusht.checks.check_environment.git") as git:
            git.side_effect = [subprocess.CalledProcessError(1, "git"), ""]
            check_patch(report, self.root, "robodojo-planner-device.patch")
            self.assertFalse(report.check.call_args.args[0])
            self.assertEqual(git.call_count, 2)
            self.assertTrue(all("--check" in c.args for c in git.call_args_list))
            git.side_effect = [""]
            check_patch(report, self.root, "robodojo-planner-device.patch")
            self.assertTrue(report.check.call_args.args[0])

    def test_empty_submodule_does_not_count_as_parent_repo(self):
        with patch("mlpj.common.preflight.git", return_value=str(self.root)):
            with self.assertRaises(ValueError):
                checkout_head(self.root / "empty")
