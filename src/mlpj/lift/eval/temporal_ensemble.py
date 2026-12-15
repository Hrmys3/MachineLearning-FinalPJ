"""ACT 时间集成（temporal ensembling）。

参考：Zhao et al., *Learning Fine-Grained Bimanual Manipulation with Low-Cost
Hardware*（ACT, RSS 2023）中的 temporal aggregation。

思路：策略每个块预测 K 步动作，但只执行前 H 步就重新观测预测。
相邻块对同一绝对步号会给出多个预测，直接丢掉旧块会让动作在块边界跳变。
时间集成保留最近 W 个块，对同一绝对步号的动作取指数加权平均：

    w_i = exp(-m * age_i)

age 以“块”为单位，最新块 age=0、权重最大；m 越大越依赖最新预测。
这样既降低块边界抖动，又让早期预测的影响随时间自然衰减。

本模块只做动作平均，不改变观测、不改变控制频率、不改变成功判据。
"""

from collections import deque

import numpy as np


class TemporalEnsembler:
    """对重叠预测块做指数加权平均。

    参数
    ----
    window : 保留的块数上限（>=1）。1 表示退化为“只用最新块”，与关闭时间集成等价。
    decay : 指数衰减系数 m（>=0）。0 表示所有块等权平均。
    action_min / action_max : 平均后再夹紧的范围，保持与环境动作空间一致。
    """

    def __init__(self, window=10, decay=0.01, action_min=-1.0, action_max=1.0,
                 average_gripper=True):
        if type(window) is not int or window < 1:
            raise ValueError('时间集成窗口必须为正整数')
        if type(decay) not in (int, float) or not np.isfinite(decay) or decay < 0:
            raise ValueError('时间集成衰减系数须为非负有限数值')
        self.window = int(window)
        self.decay = float(decay)
        self.action_min = float(action_min)
        self.action_max = float(action_max)
        self.average_gripper = bool(average_gripper)
        self.blocks = deque(maxlen=self.window)
        self.last_contributors = 0

    @classmethod
    def from_settings(cls, settings):
        """评测与离线复核共用同一配置。旧记录未标注时按关闭处理。"""
        if not settings.get("temporal_ensemble", False):
            return None
        return cls(
            window=settings["temporal_ensemble_window"],
            decay=settings["temporal_ensemble_m"],
            average_gripper=settings["temporal_ensemble_gripper"] == "average",
        )

    def add(self, start_step, chunk):
        """登记一个新预测块；start_step 为该块第 0 个动作对应的绝对步号。"""
        chunk = np.asarray(chunk, dtype=np.float64)
        if chunk.ndim != 2 or not chunk.size or not np.isfinite(chunk).all():
            raise ValueError('预测块须为非空有限矩阵 (K, action_dim)')
        if self.blocks and chunk.shape[1] != self.blocks[-1][1].shape[1]:
            raise ValueError('不同预测块的动作维度须相同')
        self.blocks.append((int(start_step), chunk.copy()))

    def action(self, step):
        """返回绝对步号 step 的集成动作；无任何块覆盖时返回 None。"""
        self.last_contributors = 0
        if not self.blocks:
            return None
        newest = len(self.blocks) - 1
        total = np.zeros(self.blocks[-1][1].shape[1], dtype=np.float64)
        weight_sum = 0.0
        contributors = 0
        for index, (start, chunk) in enumerate(self.blocks):
            offset = step - start
            if offset < 0 or offset >= len(chunk):
                continue
            age = newest - index
            weight = np.exp(-self.decay * age)
            total += weight * chunk[offset]
            weight_sum += weight
            contributors += 1
        if weight_sum == 0.0:
            return None
        self.last_contributors = contributors
        averaged = total / weight_sum
        if not self.average_gripper:
            # 夹爪消融只对位姿加权，保持最新块的开合指令。
            start, chunk = self.blocks[-1]
            offset = step - start
            if 0 <= offset < len(chunk):
                averaged = averaged.copy()
                averaged[-1] = chunk[offset][-1]
        return np.clip(averaged, self.action_min, self.action_max)

    def reset(self):
        self.blocks.clear()
        self.last_contributors = 0
