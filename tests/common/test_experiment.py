"""验证共享阶段运行器。子进程只执行本地 Python 语句。"""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from mlpj.common.experiment import Step, run_steps


class TestExperiment(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "new run"
        log = redirect_stdout(io.StringIO())
        log.__enter__()
        self.addCleanup(log.__exit__, None, None, None)

    def test_dry_run_and_existing_path(self):
        steps = [Step("never", ["missing-executable"])]
        self.assertEqual(run_steps(self.out, steps, dry_run=True, parameters_yaml="x: 1"), 0)
        self.assertFalse(self.out.exists())
        self.out.mkdir()
        with self.assertRaises(FileExistsError):
            run_steps(self.out, steps, dry_run=False)
        self.assertFalse(list(self.out.iterdir()))

    def test_failed_step_stops_later_commands(self):
        steps = [Step("first", [sys.executable, "-c", 'import os; assert os.environ["VALUE"] == "test"'],
                      {"VALUE": "test"}),
                 Step("bad", [sys.executable, "-c", "raise SystemExit(7)"]),
                 Step("never", ["missing-executable"])]
        self.assertEqual(run_steps(self.out, steps, dry_run=False), 7)
        result = json.loads((self.out / "run.json").read_text())
        self.assertEqual(result["status"], "failed")
        self.assertEqual([s["status"] for s in result["steps"]], ["completed", "failed", "pending"])
        self.assertEqual(result["steps"][1]["returncode"], 7)

    def test_missing_executable_records_failure(self):
        with self.assertRaises(FileNotFoundError):
            run_steps(self.out, [Step("bad", [str(self.out / "missing")])], dry_run=False)
        self.assertEqual(json.loads((self.out / "run.json").read_text())["status"], "failed")
