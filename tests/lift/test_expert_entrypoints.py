"""开发仓库中历史自采专家入口的输出保护。"""
from contextlib import redirect_stderr
import io
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch


class ExpertEntryPointTest(unittest.TestCase):
    def test_expert_collision_before_simulation(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stderr(io.StringIO()):
            root = Path(tmp)
            picture = root / "lift_camera_raw.png"
            picture.write_bytes(b"prior")
            scripts = Path("scripts/lift/experts").glob("*.py")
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
