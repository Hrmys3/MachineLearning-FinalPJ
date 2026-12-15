"""组员 Lift 分析入口的离线检查，不需要权重或仿真环境。"""

from pathlib import Path

import numpy as np
import pytest

from experiments.lift.execution_horizon.analyze import HORIZONS, analyze as horizons
from experiments.lift.height_sensitivity.analyze import calibrate, rescored, summarize
from experiments.lift.seed_comparison.analyze import compare
from experiments.lift.seed_comparison.make_configs import generate
from experiments.lift.success_criteria.analyze import score
from mlpj.lift.config import load_config


def test_three_criteria():
    assert score([0] * 99 + [1]) == dict(any_step=True, continuous_10=False, last_step=True)
    assert score([1] * 10 + [0] * 90) == dict(any_step=True, continuous_10=True, last_step=False)
    with pytest.raises(ValueError):
        score([1] * 99)


def test_thresholds_keep_rule_steps_out_of_first_lift():
    z = np.full((3, 100, 100), 0.80)
    z[:, :, 4:] = 0.88
    native = z > 0.84
    act = np.ones_like(native)
    act[0, 0, 4:] = False
    first, grid = rescored(z, native, act)
    assert len(grid) == 48 and all(row["hold_count"] == 100 for row in grid)
    assert first[0, 0, 0] == 0 and first[0, 0, 1] == 5
    assert summarize(first)[0]["common"] == 99
    with pytest.raises(ValueError):
        calibrate(np.array([0.88, 0.80]), np.array([False, True]))


def test_pairs_preserve_failed_ids():
    assert compare({1: (None, 0), 2: (30, 0)}, {1: (100, 1), 2: (None, 0)}) == dict(
        both=0, only_first=[2], only_second=[1], neither=0
    )
    with pytest.raises(ValueError):
        compare({1: (1, 0)}, {})


def test_horizon_last_step_and_missing_rows(tmp_path):
    csv = tmp_path / "episodes.csv"
    rows = ["执行长度H,开发初态,首次达标步,任意达标,训练种子,示范数,策略"]
    rows.extend(f"{h},{i},100,1,42,50,纯ACT" for h in HORIZONS for i in range(100))
    csv.write_text("\n".join(rows), encoding="utf-8")
    assert horizons(csv)[3]["mean_first"] == 100
    csv.write_text("\n".join(rows[:-1]), encoding="utf-8")
    with pytest.raises(ValueError):
        horizons(csv)


@pytest.mark.parametrize("with_seed43, count", [(False, 7), (True, 9)])
def test_topic_configs(tmp_path, with_seed43, count):
    output = tmp_path / "plan"
    generate(output, with_seed43=with_seed43)
    assert len(list(output.glob("*.yaml"))) == count
    for path in output.glob("*.yaml"):
        cfg = load_config(path)
        seed = cfg["train"]["seed"]
        assert cfg["train"]["budget"] == 50 and not cfg["eval"]["temporal_ensemble"]
        assert cfg["random_set"]["path"] == "data/lift/object_dev100_v1/box.hdf5"
        if seed == 42:
            assert cfg["eval"]["checkpoint"] == "outputs/lift/act_lift50_s42_v1/checkpoint.pt"
        else:
            assert seed == 43 and with_seed43
            assert Path(cfg["eval"]["checkpoint"]) == output / "train_s43/checkpoint.pt"
    with pytest.raises(FileExistsError):
        generate(output)
