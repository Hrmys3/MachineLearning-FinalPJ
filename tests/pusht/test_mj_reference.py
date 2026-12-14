"""参考数据的时间对齐、单位、命令来源与独立开发记录校验。"""

import hashlib
import io
import json

import numpy as np
import pytest

from mlpj.pusht import mj_reference as ref


def teacher():
    q = np.zeros((3, 14))
    q[:, 6] = [1, .7, .5]
    q[:, 13] = .2
    cmd = np.arange(28, dtype=np.float64).reshape(2, 14) / 30
    sample = {
        "additional_info__frequency": np.array(25),
        "synchronized__simulation_time_before_after_s": np.array([[0, .04], [.04, .08]]),
        "synchronized__sent_target": cmd,
        "synchronized__coverage_after": np.array([.2, .6]),
    }
    t = np.array([[x, 0, .7725, 1, 0, 0, 0] for x in (0, .01, .02)])
    for field, states in (("qpos", q), ("t_pose", t), ("target_t_pose", t * 1)):
        sample[f"synchronized__{field}_before"] = states[:-1].copy()
        sample[f"synchronized__{field}_after"] = states[1:].copy()
    for k, values in (("action", cmd), ("state", q[:-1])):
        for key, part in zip(ref._KEYS, np.split(values, [6, 7, 13], axis=1)):
            sample[f"{k}__{key}s"] = part.copy()
    return sample


def test_command_and_state_are_not_swapped():
    source = teacher()
    actions, q, t, pad, coverage = ref._teacher(source, 2)
    np.testing.assert_array_equal(actions, source["synchronized__sent_target"])
    assert q.shape == (3, 16)
    assert np.allclose(q[:, 6:8], np.array([[.044], [.0278], [.017]]))
    assert np.allclose(q[:, 14:16], .0008)
    assert t[:, 0].tolist() == [0, .01, .02]
    assert coverage.tolist() == [.2, .6]


@pytest.mark.parametrize("field", [
    "synchronized__qpos_after", "synchronized__t_pose_after",
    "synchronized__simulation_time_before_after_s", "action__right_arm_joint_states",
    "synchronized__coverage_after", "synchronized__sent_target",
])
def test_corrupt_reference_rejected(field):
    source = teacher()
    source[field].flat[0] = np.nan if "coverage" in field or "sent_target" in field else 1.5
    with pytest.raises(ValueError):
        ref._teacher(source, 2)


def test_command_digest_tampering(monkeypatch):
    data = io.BytesIO()
    np.savez(data, **teacher())
    monkeypatch.setattr(ref.Path, "read_bytes", lambda self: data.getvalue())
    monkeypatch.setitem(ref._TEACHERS, "05", (2, "incorrect"))
    with pytest.raises(ValueError, match="SHA256"):
        ref.load_reference("05")


def test_archive_clip_only_when_mapping_targets():
    command = np.zeros((1, 14))
    command[0, [6, 13]] = [-.1, 1.04]
    fingers = ref._expand(command)[0, [6, 7, 14, 15]]
    assert fingers == pytest.approx([-.01, -.01, .044, .044])
    assert command[0, [6, 13]].tolist() == [-.1, 1.04]


def test_unknown_names_are_not_resolved():
    with pytest.raises(ValueError, match="未支持"):
        ref.load_reference("10")


@pytest.mark.parametrize("name,n", [
    ("04", 843), ("05", 460), ("09", 667), ("first05", 156), ("fixed92", 373), ("negative00", 600),
])
def test_development_sources_if_available(name, n):
    try:
        r = ref.load_reference(name)
    except FileNotFoundError as exc:
        pytest.skip(f"本机缺少参考记录 {exc.filename}")
    assert r.actions.shape == (n, 14)
    assert r.q.shape == (n + 1, 16)
    assert r.t.shape == r.pad.shape == (n + 1, 7)
    assert r.coverage.shape == (n,)
    assert r.metadata["gripper_measured"] == (name in ref._LOGS)
    assert r.metadata["command_sha256"] == hashlib.sha256(r.actions.astype("<f8").tobytes()).hexdigest()
    json.dumps(r.metadata, allow_nan=False)
    if name == "05":
        assert r.metadata["command_sha256"] == "5caa0649a7119b8aedae9f57bc1a50f657ba11f00449329512f1cf567bf5e602"
        assert r.coverage[-1] == pytest.approx(.79544183)
    if name == "first05":
        assert r.q[1, 14:16] == pytest.approx([.035988968, .035925440])
    if name == "fixed92":
        assert r.metadata["layout_id"] is None
        assert r.coverage[-1] == pytest.approx(.83536326)
