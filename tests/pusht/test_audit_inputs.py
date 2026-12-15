"""独立审计入口的资源选择与失败提示，无需 GPU 或历史模型。"""

import json
import runpy
import sys

import pytest

from mlpj.common.paths import PROJECT_ROOT


CHECKS = PROJECT_ROOT / "scripts/pusht/checks"


def test_contact_audit_honors_expert_location_and_checks_hash(tmp_path, monkeypatch, capsys):
    split = json.loads((PROJECT_ROOT / "configs/pusht/splits_v1.json").read_text())
    model = tmp_path / "templates"
    model.mkdir()
    (model / "head.npz").touch()
    report = {"train_episode_ids": split["train50"], "expert_events_sha256": "wrong"}
    (model / "report.json").write_text(json.dumps(report))
    expert = tmp_path / "recording"
    (expert / "replay").mkdir(parents=True)
    (expert / "replay/step_events.jsonl").write_text("{}\n")
    script = CHECKS / "audit_contact_windows.py"
    monkeypatch.setenv("PUSHT_FIXED92_EXPERT_RUN", str(expert))
    monkeypatch.setattr(sys, "argv", [str(script), "--model-dir", str(model)])
    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(script), run_name="__main__")
    assert error.value.code == 2
    assert "SHA256" in capsys.readouterr().err


def test_decision_audit_reports_requested_missing_input(tmp_path, monkeypatch, capsys):
    script = CHECKS / "audit_release_decisions.py"
    missing = tmp_path / "missing.json"
    monkeypatch.setattr(sys, "argv", [str(script), "--previous", str(missing)])
    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(script), run_name="__main__")
    assert error.value.code == 2
    assert str(missing) in capsys.readouterr().err
