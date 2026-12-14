"""检查新训练与评测的参数传递，不运行训练或仿真。"""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import runpy
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from scripts.lift.tools.run_experiment import main
from mlpj.lift.config import load_config


class TestLiftExperiment(unittest.TestCase):
    def test_new_checkpoint_and_frozen_parameters(self):
        with tempfile.TemporaryDirectory() as tmp, patch("mlpj.common.experiment.subprocess.run") as run:
            run.return_value.returncode = 0
            out = Path(tmp) / "ph50"
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(["--output", str(out), "--budget", "50",
                                       "--decoder-output-layer", "-1",
                                       "--policy", "act", "--execution-horizon", "2"]), 0)
            config = load_config(out / "parameters.yaml")
            self.assertEqual(config["train"]["budget"], 50)
            self.assertEqual(config["model"]["decoder_output_layer"], -1)
            self.assertEqual(config["train"]["output"], str(out / "train"))
            self.assertEqual(config["eval"]["checkpoint"], str(out / "train/checkpoint.pt"))
            self.assertEqual(config["eval"]["policy"], "act")
            self.assertEqual(config["eval"]["execution_horizon"], 2)
            report = json.loads((out / "run.json").read_text())
            self.assertEqual(report["status"], "completed")
            self.assertEqual([s["name"] for s in report["steps"]],
                             ["environment", "splits", "cache", "states", "train", "eval"])
            self.assertIn("--reuse-existing", run.call_args_list[3].args[0])
            for call in run.call_args_list[-2:]:
                command = call.args[0]
                self.assertEqual(command[command.index("--decoder-output-layer") + 1], "-1")
            evaluation = run.call_args.args[0]
            self.assertIn(str(out / "train/parameters.yaml"), evaluation)
            self.assertIn(str(out / "train/checkpoint.pt"), evaluation)
            self.assertEqual(run.call_args.kwargs["env"]["ACT_PRETRAINED"], "0")

    def test_valid_and_horizon(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config()
            config["eval"]["initial_states"] = "valid"
            source = Path(tmp) / "valid.yaml"
            source.write_text(yaml.safe_dump(config))
            out = Path(tmp) / "out"
            args = ["--config", str(source), "--output", str(out), "--dry-run"]
            with redirect_stdout(io.StringIO()) as stream:
                self.assertEqual(main(args), 0)
            self.assertNotIn("prepare_random_lift_states", stream.getvalue())
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                main([*args, "--execution-horizon", "21"])
            self.assertFalse(out.exists())

    def test_expert_and_camera_collision_before_simulation(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stderr(io.StringIO()):
            root = Path(tmp)
            picture = root / "lift_camera_raw.png"
            picture.write_bytes(b"prior")
            scripts = [*Path("scripts/lift/experts").glob("*.py"),
                       Path("scripts/lift/checks/test_lift_camera.py")]
            for script in scripts:
                with self.subTest(script=script), patch.object(sys, "argv", [str(script), "--output", tmp]):
                    with self.assertRaises(SystemExit) as stopped:
                        runpy.run_path(str(script), run_name="__main__")
                    self.assertEqual(stopped.exception.code, 2)
            new = root / "new"
            collect = "scripts/lift/experts/collect_lift.py"
            with patch.object(sys, "argv", [collect, "--data-dir", tmp, "--output", str(new)]):
                with self.assertRaises(SystemExit):
                    runpy.run_path(collect, run_name="__main__")
            self.assertFalse(new.exists())
            self.assertEqual(picture.read_bytes(), b"prior")
