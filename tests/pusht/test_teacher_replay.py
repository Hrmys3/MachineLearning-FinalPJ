"""不依赖 GPU、资产或权重的教师重放协议检查。"""

import numpy as np

from experiments.pusht.teacher_replay.__main__ import RecordedCommands
from experiments.pusht.teacher_replay.protocol import FIELDS, fixed_order, plan, teacher_order


def test_teacher_sampling():
    order = teacher_order()  # 同时检查原实验 sampling.npy 的 SHA-256
    assert order.shape == (13421, 8, 2)
    assert len(set(map(tuple, order.reshape(-1, 2)[:1970]))) == 1970
    assert fixed_order(True).reshape(-1, 4, 2)[:, :, 1].min(axis=1).max() < 10


def test_teacher_plan():
    jobs = plan()
    assert len({(j["model"], j["layout"], j["steps"], j["horizon"]) for j in jobs}) == len(jobs) == 21
    assert {j["layout"] for j in jobs} == {4, 5, 9, 1, 3, 8}


def test_teacher_command_order():
    source = RecordedCommands.__new__(RecordedCommands)
    source.commands = np.arange(28).reshape(2, 14)
    source.call("reset")
    for row in source.commands:
        action, = source.call("get_action")
        assert tuple(action) == FIELDS
        assert [len(x) for x in action.values()] == [6, 1, 6, 1]
        np.testing.assert_array_equal(np.concatenate(list(action.values())), row)
