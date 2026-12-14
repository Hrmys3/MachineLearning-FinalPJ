"""不依赖 Isaac Sim、策略或权重的双 X5 物理检查。"""
import numpy as np
import pytest

mj = pytest.importorskip("mujoco")
from mlpj.pusht.mj_env import (ARMS, ASSETS, FINGERS, HOME, PushTEnv,
                               layout_poses, native_target)


def test_native_commands():
    a = np.arange(14, dtype=float) * .01
    q = native_target(a)
    assert np.allclose(q[ARMS], np.delete(a, [6, 13]))
    assert np.allclose(q[FINGERS], np.repeat(.054 * a[[6, 13]] - .01, 2))
    a[[6, 13]] = [-2, 2]
    assert np.allclose(native_target(a)[FINGERS], [-.01, -.01, .044, .044])
    with pytest.raises(ValueError):
        native_target(np.full(14, np.nan))
    with pytest.raises(ValueError):
        native_target(np.zeros(16))


def test_sealed_layouts():
    for n in (-1, 10, 29, 30):
        with pytest.raises(ValueError):
            layout_poses(n)


@pytest.fixture(scope="module")
def env():
    if not (ASSETS / "Robots/x5/X5A.urdf").exists():
        pytest.skip("未准备 X5 资产")
    return PushTEnv()


def test_reset_and_rate(env):
    env.reset()
    m = env.model
    assert m.nq == 23 and m.nu == 16 and m.ncam == 0
    assert m.body("T").mass[0] == pytest.approx(.35)
    assert np.allclose(env.data.qpos[:16], HOME)
    assert np.allclose(env.data.body("pad").xpos, env.pad[:3])
    assert not m.geom("pad_bar").contype[0]
    step = np.tile([0.] * 6 + [1.], 2)
    for _ in range(25):
        env.step(step, monitor=True)
    assert env.first_contact is None
    assert env.data.time == pytest.approx(1.)
    assert np.linalg.norm(env.data.qpos[16:18]-env.start[:2]) < 1e-5
    assert np.max(abs(env.data.qpos[:16]-HOME)) < 1e-4
    env.reset()
    assert env.index == 0 and env.data.time == 0.
    assert np.all(env.data.qvel == 0.)


def test_pose_reset_isolation(env):
    env.reset()
    initial = env.data.qpos.copy()
    p = env.pad.copy()
    p[0] += .03
    env.reset(pad_pose=p)
    assert np.allclose(env.data.body("pad").xpos, p[:3])
    env.reset()
    assert np.array_equal(initial, env.data.qpos)
    assert np.allclose(env.data.body("pad").xpos, env.initial[1][:3])
    with pytest.raises(ValueError):
        env.reset(np.zeros(14))


def test_real_contact_determinism(env):
    from mlpj.pusht.mj_reference import load_reference
    try:
        ref = load_reference("05")
    except FileNotFoundError:
        pytest.skip("未准备 05 实发命令")
    states = []
    for _ in range(2):
        env.reset(ref.q[0], ref.t[0], ref.pad[0])
        states.append(np.stack([env.step(u, monitor=True) for u in ref.actions[:99]]))
        assert env.first_contact and abs(env.first_contact[0]-79) <= 2
        assert np.linalg.norm(states[-1][-1, 16:18]-ref.t[99, :2]) < .010
    np.testing.assert_array_equal(*states)


def test_mechanical_limits(env):
    env.reset()
    m = env.model
    assert np.all(m.jnt_actfrcrange[:16] == [-100, 100])
    assert np.all(m.geom_conaffinity[m.geom_contype == 2] == 3)
    for _ in range(24):
        env.step(np.tile([.35, 0., 0., 0., 0., 0., 0.], 2))
        assert np.all((env.data.qpos[FINGERS] >= 0.) & (env.data.qpos[FINGERS] <= .044))
        assert np.max(abs(env.data.qvel[ARMS])) <= 5.
    assert np.max(env.data.qpos[FINGERS]) < 1e-5
    assert np.allclose(env.data.ctrl[FINGERS], -.010)
