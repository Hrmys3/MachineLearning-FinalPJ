"""用临时文件和模拟的双端进程检查 Push-T 分组评测，不启动 Isaac、CUDA 或网络。"""

import importlib.util
import json
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace

import pytest

from mlpj.pusht import eval_batch as batch


@pytest.fixture
def options(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "parameters.yaml").write_text("budget: train50\ndecoder_output_layer: -1\n")
    (model / "policy_best.ckpt").write_bytes(b"best")
    (model / "dataset_stats.pkl").write_bytes(b"stats")
    return ["--checkpoint-dir", str(model), "--output", str(tmp_path / "run"),
            "--policy-python", "policy-python", "--sim-python", "sim-python",
            "--policy-gpu", "GPU-policy", "--sim-gpu", "GPU-sim", "--sim-index", "0",
            "--execution-horizon", "5", "--isolate-cuda"]


@pytest.mark.parametrize("entry", ["eval_act_one", "eval_act_development", "eval_act_final"])
def test_help_without_simulation_dependencies(entry):
    script = f"scripts/pusht/eval/{entry}.py"
    result = subprocess.run([sys.executable, "-B", "-S", script, "--help"], cwd=batch.ROOT,
                            check=True, capture_output=True, text=True)
    assert "--final-plan" not in result.stdout
    assert ("--layouts" in result.stdout) == (entry == "eval_act_development")


@pytest.mark.parametrize("final_test, extra", [
    (True, ["--layouts", "10"]),
    (False, ["--layouts", "1", "1"]),
    (False, ["--layouts", "10"]),
    (False, ["--layouts", "30"]),
    (True, ["--policy-gpu", "GPU-sim"]),
    (True, ["--execution-horizon", "51"]),
])
def test_reject_invalid_plan_before_output(options, final_test, extra, tmp_path):
    with pytest.raises(SystemExit) as raised:
        batch.main(description="test", final_test=final_test, argv=options + extra)
    assert raised.value.code == 2
    assert not (tmp_path / "run").exists()


def test_missing_model_has_zero_attempts_and_full_denominator(options, tmp_path):
    options += ["--checkpoint-dir", str(tmp_path / "absent")]
    with pytest.raises(FileNotFoundError):
        batch.main(description="test", final_test=True, argv=options)
    result = json.loads((tmp_path / "run/result.json").read_text())
    assert result["attempted"] == 0 and result["planned_denominator"] == 20
    assert result["preflight_error"] and result["unattempted_layouts"] == list(range(10, 30))


def test_decoder_conflict_before_launch(options, tmp_path):
    with pytest.raises(ValueError, match="decoder_output_layer mismatch"):
        batch.main(description="test", final_test=False, argv=options + ["--decoder-output-layer", "0"])
    result = json.loads((tmp_path / "run/result.json").read_text())
    assert result["attempted"] == 0 and result["planned_denominator"] == 10


def test_dispatch_rejects_skipped_layout(options):
    args = batch.parse_args("test", True, options)
    args.output.mkdir()
    batch.freeze_plan(args)
    (args.output / "result.json").write_text(json.dumps(batch.summary(args, [])))
    dest = args.output / "layout_11"
    client = SimpleNamespace(layout_id=11, checkpoint="best", checkpoint_dir=args.checkpoint_dir,
                             final_plan=args.output / "parameters.json", output=dest / "client",
                             server_protocol=dest / "server/protocol.json")
    with pytest.raises(ValueError, match="complete final test plan"):
        batch.validate_final_client(client)


def test_client_and_diagnostic_layout_boundaries(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("test_link", batch.ROOT / "scripts/pusht/checks/check_act_eval_link.py")
    link = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(link)
    args = SimpleNamespace(evaluation=True, steps=600, checkpoint="best", layout_id=10,
                           output=tmp_path / "test")
    with pytest.raises(ValueError, match="development"):
        link.main(args)
    for layout in (9, 30):
        args.layout_id = layout
        with pytest.raises(ValueError, match="final test"):
            link.main(args, final_test=True)
    args.layout_id = 10
    args.checkpoint = "last"
    with pytest.raises(ValueError, match="final test"):
        link.main(args, final_test=True)

    def stop_at_preflight(args):
        raise RuntimeError("mock preflight")

    monkeypatch.setattr(link, "check_gpu", stop_at_preflight)
    args.checkpoint = "best"
    with pytest.raises(RuntimeError, match="mock preflight"):
        link.main(args, final_test=True)
    assert args.verify_layout_file
    args.steps = 1000
    with pytest.raises(ValueError, match="development"):
        link.main(args)
    args.layout_id = 30
    args.output = tmp_path / "reserve"
    with pytest.raises(RuntimeError, match="mock preflight"):
        link.main(args)


def install_processes(monkeypatch, *, final=True, failure=None):
    """真实解析批量和单布局命令，模拟策略服务及仿真函数的输出。"""
    dispatched = []
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-policy")

    class Server:
        returncode = None

        def __init__(self, command, **kwargs):
            assert command[:2] == ["policy-python", "scripts/pusht/checks/serve_act_policy.py"]
            assert command[command.index("--checkpoint") + 1] == "best"
            assert "--evaluation" in command
            self.output = Path(command[command.index("--output") + 1])
            self.output.mkdir()
            model = Path(command[command.index("--checkpoint-dir") + 1])
            protocol = dict(checkpoint_name="policy_best.ckpt",
                            decoder_output_layer=int(command[command.index("--decoder-output-layer") + 1]),
                            parameters_sha256=batch.digest(model / "parameters.yaml"),
                            checkpoint_sha256=batch.digest(model / "policy_best.ckpt"),
                            stats_sha256=batch.digest(model / "dataset_stats.pkl"),
                            execution_horizon=int(command[command.index("--execution-horizon") + 1]),
                            max_actions=int(command[command.index("--max-actions") + 1]))
            if failure == "wrong_layer" and dispatched:
                protocol["decoder_output_layer"] = 0
            if failure == "changed" and dispatched:
                protocol["checkpoint_sha256"] = "new model"
            (self.output / "protocol.json").write_text(json.dumps(protocol))
            (self.output / "port.json").write_text('{"url": "ws://127.0.0.1:9876"}')

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = int(failure == "server")
            (self.output / "result.json").write_text(json.dumps({"ok": not self.returncode, "action_requests": 24}))

        def wait(self, timeout):
            return self.returncode

    def simulate(args, *, final_test):
        assert final_test == final
        assert args.checkpoint == "best" and args.steps == 600 and args.evaluation
        assert args.verify_layout_file
        assert args.port == 9876 and args.isolate_cuda
        if final:
            assert args.final_plan.name == "parameters.json"
        layout = args.layout_id
        dispatched.append(layout)
        args.output.mkdir()
        result = dict(ok=True, layout_id=layout, planned_actions=600, completed_actions=24,
                      native_end_flag=True, native_task_success=layout % 2 == 0,
                      coverage_sustained_success=layout % 3 == 0, terminated_early=True)
        (args.output / "result.json").write_text(json.dumps(result))
        return int(failure == "client")

    def client(command, **kwargs):
        assert command[:2] == ["sim-python", "scripts/pusht/eval/eval_act_one.py"]
        assert "CUDA_VISIBLE_DEVICES" not in kwargs["env"]
        monkeypatch.setattr(sys, "argv", command[1:])
        with pytest.raises(SystemExit) as raised:
            runpy.run_path(str(batch.ROOT / command[1]), run_name="__main__")
        return SimpleNamespace(returncode=raised.value.code)

    monkeypatch.setitem(sys.modules, "check_act_eval_link", SimpleNamespace(main=simulate))
    monkeypatch.setattr(batch.subprocess, "Popen", Server)
    monkeypatch.setattr(batch.subprocess, "run", client)
    return dispatched


def test_full_final_test_frozen_plan_and_no_overwrite(options, tmp_path, monkeypatch):
    dispatched = install_processes(monkeypatch)
    assert batch.main(description="test", final_test=True, argv=options) == 0
    run = tmp_path / "run"
    plan = json.loads((run / "parameters.json").read_text())
    assert dispatched == plan["layouts"] == list(range(10, 30))
    assert plan["layout_set"] == "final_test" and plan["budget"] == "train50"
    assert plan["execution_horizon"] == 5 and plan["max_actions"] == 600
    result = json.loads((run / "result.json").read_text())
    assert result["ok"] and result["attempted"] == result["completed"] == result["planned_denominator"] == 20
    assert result["native_successes"] == 10 and result["coverage_successes"] == 6
    assert result["joint_successes"] == 3 and result["joint_success_rate"] == 3 / 20
    with pytest.raises(FileExistsError):
        batch.main(description="test", final_test=True, argv=options)
    assert json.loads((run / "result.json").read_text()) == result


def test_development_subset_keeps_requested_order(options, tmp_path, monkeypatch):
    dispatched = install_processes(monkeypatch, final=False)
    args = options + ["--layouts", "9", "0"]
    assert batch.main(description="test", final_test=False, argv=args) == 0
    assert dispatched == [9, 0]
    result = json.loads((tmp_path / "run/result.json").read_text())
    assert result["planned_denominator"] == 2 and result["joint_success_rate"] == .5


@pytest.mark.parametrize("failure", ["server", "client", "changed", "wrong_layer"])
def test_infrastructure_failure_keeps_denominator_and_previous_results(options, tmp_path, monkeypatch, failure):
    dispatched = install_processes(monkeypatch, failure=failure)
    assert batch.main(description="test", final_test=True, argv=options) == 1
    result = json.loads((tmp_path / "run/result.json").read_text())
    completed = int(failure in ("changed", "wrong_layer"))
    assert dispatched == [10]
    assert not result["ok"] and result["completed"] == completed
    assert result["planned_denominator"] == 20 and result["attempted"] == completed + 1
    assert result["failed_layouts"] == [10 + completed]
    assert result["unattempted_layouts"] == list(range(11 + completed, 30))
    assert result["native_success_rate"] == completed / 20
    assert result["rounds"][-1]["runner_error"]
