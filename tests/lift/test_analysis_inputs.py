"""诊断汇总不能把缺失输入写成零失败。"""

import json
import runpy
import sys

import pytest

from mlpj.common.paths import PROJECT_ROOT
from mlpj.lift.eval.analyze_phase_diagnostics import main as analyze_phases, planned_episodes


OBJECT_ANALYSIS = PROJECT_ROOT / "experiments/lift/object_types_failure_analysis_v1/analyze.py"


def test_object_analysis_requires_input_before_creating_output(tmp_path, monkeypatch):
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [str(OBJECT_ANALYSIS), "--input", str(tmp_path / "absent"), "--output", str(out)])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(OBJECT_ANALYSIS), run_name="__main__")
    assert exc.value.code == 2
    assert not out.exists()


def test_object_analysis_rejects_partial_batch_and_wrong_shape(tmp_path):
    paired = runpy.run_path(str(OBJECT_ANALYSIS))["paired_episodes"]
    box = tmp_path / "box"
    box.mkdir()
    (box / "config.json").write_text(json.dumps({"episode_ids": list(range(100))}))
    metrics = {"n": 100, "completed": 99, "process_failures": 1}
    (box / "metrics.json").write_text(json.dumps(metrics))
    with pytest.raises(ValueError, match="完整评测"):
        paired(tmp_path)
    metrics.update(completed=100, process_failures=0)
    (box / "metrics.json").write_text(json.dumps(metrics))
    (box / "episode_0000").mkdir()
    (box / "episode_0000/result.json").write_text(json.dumps(
        {"episode_id": 0, "object_variant": {"kind": "sphere"}, "steps": 100, "success_any": True}
    ))
    with pytest.raises(ValueError, match="物体"):
        paired(tmp_path)


def test_result_without_predictions_cannot_create_phase_summary(tmp_path, monkeypatch):
    out = tmp_path / "out"
    (tmp_path / "config.json").write_text('{"episode_ids":[0]}')
    episode = tmp_path / "episode_0000"
    episode.mkdir()
    (episode / "result.json").write_text('{"episode_id":0}')
    (episode / "steps.csv").write_text("step\n1\n")
    monkeypatch.setattr(sys, "argv", ["analysis", "--input", str(tmp_path), "--output", str(out)])
    with pytest.raises(ValueError, match="predictions.jsonl"):
        analyze_phases()
    assert not out.exists()


def test_only_planned_ids_are_accepted_once(tmp_path):
    (tmp_path / "config.json").write_text('{"episode_ids":[7]}')
    episode = tmp_path / "episode_0007"
    episode.mkdir()
    for name in ("steps.csv", "physical_states.jsonl", "predictions.jsonl"):
        (episode / name).write_text("sample")
    (episode / "result.json").write_text('{"episode_id":7}')
    (tmp_path / "episode_0008").mkdir()
    assert planned_episodes([tmp_path]) == [episode]
    with pytest.raises(ValueError, match="重复"):
        planned_episodes([tmp_path, tmp_path])
