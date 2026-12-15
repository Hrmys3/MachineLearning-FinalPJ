"""用手算的合成轨迹检查集成、接管边界及配对分析，不需要仿真或权重。"""

import csv
import json
import runpy

import pytest

from mlpj.common.paths import PROJECT_ROOT
from mlpj.lift.config import load_config
from mlpj.lift.eval.analyze_phase_diagnostics import summarize_episode


def write_batch(folder, enabled):
    settings = load_config()
    settings["eval"].update(steps=4, execution_horizon=1, temporal_ensemble=enabled, temporal_ensemble_m=0.)
    config = dict(episode_ids=[1], split="random_development", policy="act_hold", parameters=settings,
                  checkpoint_sha256="model", splits_sha256="splits", random_set_sha256="dev", prediction_horizon=2)
    episode = folder / "episode_0001"
    episode.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps(config))
    result = {**settings["eval"], "episode_id": 1, "hold_rule_start_step": 4,
              "success_any": True, "first_lift_step": None, "first_lift_hold_status": "no_confirmed_lift"}
    (episode / "result.json").write_text(json.dumps(result))
    predictions, states, rows = [], [], []
    for t, command in enumerate((-.5, .5, .5, .5)):
        if t < 3:
            predictions.append(dict(t=t, H=1, selected_offsets=[0], clipped=[[0.] * 6 + [command]] * 2))
        gripper = 0. if enabled and t == 1 else command
        source = "hold_rule" if t == 3 else "act_te" if enabled else "act"
        action = [0.] * 6 + [gripper]
        contacts = dict(left_fingerpad_cube=True, right_fingerpad_cube=t == 3,
                        left_finger_table=False, right_finger_table=False)
        states.append(dict(step=t + 1, action_source=source, action=action, after=dict(contacts=contacts)))
        rows.append(dict(step=t + 1, action_source=source, native_success=int(t >= 2),
                         **{f"action_{i}": v for i, v in enumerate(action)}))
    for name, data in (("predictions", predictions), ("physical_states", states)):
        (episode / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in data))
    with (episode / "steps.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return episode


def test_raw_closing_and_executed_closing_are_distinct(tmp_path):
    episode = write_batch(tmp_path, True)
    record = summarize_episode(episode)
    assert record["blocks_with_closing"] == 2
    assert record["blocks_with_executed_closing"] == 1
    assert record["first_ACT_positive_step"] == 3
    assert record["first_ACT_native_success_step"] == 3
    assert record["first_both_fingerpads_cube_step"] == 4
    assert record["first_ACT_both_fingerpads_cube_step"] is None
    altered = json.loads((episode / "result.json").read_text())
    altered["temporal_ensemble_gripper"] = "latest"
    (episode / "result.json").write_text(json.dumps(altered))
    with pytest.raises(AssertionError):
        summarize_episode(episode)


def test_compare_requires_matching_weights_and_excludes_takeover(tmp_path):
    compare = runpy.run_path(str(PROJECT_ROOT / "experiments/lift/temporal_ensemble/analyze.py"))["compare"]
    off, on = tmp_path / "off", tmp_path / "on"
    write_batch(off, False)
    write_batch(on, True)
    result = compare(off, on)
    assert result["off"]["success_any"] == result["on"]["success_any"] == 1
    assert result["off"]["mean_delta_act"] == .5
    assert result["on"]["mean_delta_act"] == .5
    assert result["on"]["mean_delta_all"] == pytest.approx(1 / 3)
    assert result["only_on"] == result["only_off"] == []
    config = json.loads((on / "config.json").read_text())
    config["checkpoint_sha256"] = "another model"
    (on / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="checkpoint_sha256"):
        compare(off, on)
