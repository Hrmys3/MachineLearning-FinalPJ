"""真实资产轮廓的几何与坐标变换回归。"""

import pytest

from mlpj.pusht.coverage import CoverageTracker, PAD_OUTLINE, T_OUTLINE, projected_outline, target_coverage


def pose(x=0, y=0, qw=1, qz=0):
    return (x, y, 0, qw, 0, 0, qz)


def test_asset_outlines_and_synthetic_positions():
    assert projected_outline(T_OUTLINE, pose()).area == pytest.approx(.0024)
    assert projected_outline(PAD_OUTLINE, pose()).area == pytest.approx(.00264)
    assert target_coverage(pose(), pose()) == pytest.approx(.87878788, abs=1e-7)
    assert target_coverage(pose(.02), pose()) == pytest.approx(.46969697, abs=1e-7)
    assert target_coverage(pose(.2), pose()) == 0


def test_same_world_transform_preserves_coverage_and_quaternion_sign():
    baseline = target_coverage(pose(), pose())
    # 同一世界平移和旋转不改变相对几何；q和-q表示同一旋转。
    assert target_coverage(pose(.3, -.2, .70710678, .70710678),
                           pose(.3, -.2, .70710678, .70710678)) == pytest.approx(baseline)
    assert target_coverage(pose(.3, -.2, -.70710678, -.70710678),
                           pose(.3, -.2, .70710678, .70710678)) == pytest.approx(baseline)


def test_layout_zero_existing_rollout_is_separated():
    # 此布局的实际位姿曾在仿真中捕获；T离目标约31.6 cm。
    t = (-.4174956977367401, -.116932712495327, .7724999785423279,
         .9894192814826965, 0, 0, .14508426189422607)
    pad = (-.11133503168821335, -.19408635795116425, .7649999856948853,
           .3725528120994568, 0, 0, .9280110001564026)
    assert target_coverage(t, pad) == 0


def test_hold_counts_only_consecutive_action_observations():
    tracker = CoverageTracker(0, hold_actions=3)
    assert tracker.observe(1, pose(), pose())["eligible_streak"] == 1
    assert tracker.observe(2, pose(.2), pose())["eligible_streak"] == 0
    assert tracker.observe(3, pose(), pose())["eligible_streak"] == 1
    assert tracker.summary(0)["coverage_hold_status"] == "insufficient_window"
    tracker.observe(4, pose(), pose())
    tracker.observe(5, pose(), pose())
    summary = tracker.summary(0)
    assert summary["coverage_first_threshold_action"] == 1
    assert summary["coverage_first_sustained_action"] == 3
    assert summary["coverage_sustained_success"] is True
