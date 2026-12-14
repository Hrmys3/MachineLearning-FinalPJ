"""纯 NumPy 离线配对统计，无需加载模型。"""
import numpy as np
import pytest

from mlpj.pusht.mj_act_metrics import compare, errors, windows, pool_metrics, per_frame


def test_windows_start_at_t_and_mask_end():
    x = np.tile(np.arange(4)[:, None], (1, 14))
    y, ok = windows(x, 5)
    assert ok.sum() == 10
    np.testing.assert_array_equal(y[ok][:, 0], [0, 1, 2, 3, 1, 2, 3, 2, 3, 3])
    assert not ok[-1, 1:].any()


def test_split_units_and_raw_gripper():
    y = np.zeros((1, 14))
    p = y.copy()
    p[:, 6] = 1.5
    p[:, 13] = -0.5
    p[:, :6] = 2
    r = errors(p, y, np.ones(14))
    assert r["left_rad"] == 2. and r["right_rad"] == 0. and r["arm_rad"] == 1.
    assert r["gripper"] == 1. and r["gripper_clipped_mae"] == .5
    assert r["gripper_oob_fraction"] == 1.
    with pytest.raises(ValueError):
        errors(p, y, np.zeros(14))


def test_camera_bits_and_independent_layouts():
    p = np.zeros((3, 8, 50, 14))
    p[:, 2, :, 0] = 12
    p[:, 7, :, 0] = 24
    dev = compare(p, np.ones(14))
    assert dev["50"]["drift"]["right"]["slots"] == 150
    assert "to_teacher" not in dev["50"]
    r = dev["50"]["drift"]
    assert [r[k]["arm_rad"] for k in ("left", "right", "mujoco")] == [0, 1, 2]
    assert next(per_frame(p, np.ones(14)))["drift_mujoco_rad"] == 2


def test_episode_end_and_aggregate_weight():
    x = np.zeros((3, 14))
    p = np.zeros((3, 8, 50, 14))
    p[-1, 7, 1:] = 77
    p[-1, 7, 0] = 6
    h = compare(p, np.ones(14), x, x)["50"]
    assert h["drift"]["mujoco"]["arm_rad"] == 1.
    assert h["to_teacher"]["mujoco"]["slots"] == 6
    assert list(per_frame(p, np.ones(14), x, x))[-1]["mujoco_teacher_rad"] == 6.
    episodes = [(p[:, 0], x, x), (p[-1:, 0]+9, x[:1]+9, x[:1]+9)]
    r = pool_metrics(episodes, np.ones(14))["5"]["isaac"]
    assert r["slots"] == 7 and r["norm_l1"] == 0.
