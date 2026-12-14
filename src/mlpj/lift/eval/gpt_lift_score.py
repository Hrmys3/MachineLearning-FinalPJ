"""整轮结束后核对 GPT-Direct 的动作和日志，离线统计抬升与保持指标。"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from mlpj.lift.eval.lift_protocol import FirstLiftMetric


def _metrics(successes, frequency):
    metric = FirstLiftMetric(control_freq=frequency)
    first_success = first_loss = None
    streak = longest = 0
    for step, success in enumerate(successes, start=1):
        metric.update(success)
        if success and first_success is None:
            first_success = step
        if not success and first_success is not None and first_loss is None:
            first_loss = step
        streak = streak + 1 if success else 0
        longest = max(longest, streak)
    hold = metric.result()
    return {
        **hold,
        "success_any": any(successes),
        "success_final": successes[-1],
        "first_success_step": first_success,
        "first_native_failure_after_success": first_loss,
        "max_native_success_streak_steps": longest,
        "max_native_success_streak_seconds": longest / frequency,
        "stable_native_success_10_steps": longest >= 10,
        "first_stable_success_confirmation_step": hold["first_lift_confirmation_step"],
    }


def _validate_decisions(decisions, steps, horizon):
    """按动作块的起点复原动作序列，末块可短于 H。"""
    actions = []
    waits = []
    rejected = 0
    for decision in decisions:
        start = len(actions)
        if start >= steps or decision["step_before"] != start:
            raise ValueError(f"第 {start} 步后的决策顺序有误")
        block = np.asarray(decision["actions"])
        if block.shape != (min(horizon, steps - start), 7) or block.dtype.kind not in "fiu":
            raise ValueError(f"第 {start} 步后的动作块形状或类型有误")
        if not np.isfinite(block).all() or (np.abs(block) > 1).any():
            raise ValueError(f"第 {start} 步后的动作无效或超出 [-1, 1]")
        wait = decision["wait_seconds"]
        invalid = decision.get("invalid_attempts", 0)
        if not math.isfinite(wait) or wait < 0 or type(invalid) is not int or invalid < 0:
            raise ValueError(f"第 {start} 步后的等待时间或拒绝计数有误")
        actions.extend(block)
        waits.append(wait)
        rejected += invalid
    if len(actions) != steps:
        raise ValueError(f"决策只覆盖了 {len(actions)}/{steps} 步")
    return actions, waits, rejected


def score_episode(output: Path) -> tuple[dict, dict]:
    """核对完整轨迹后生成两个报告。已存在的报告只允许原样复核。"""
    config = json.loads((output / "config.json").read_text())
    steps, horizon, frequency = (config[k] for k in ("steps", "execution_horizon", "control_freq"))
    if steps <= 0 or horizon <= 0 or frequency != 20:
        raise ValueError("Lift 需要正的步数与执行长度，控制频率须为 20 Hz")
    with (output / "steps.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != steps:
        raise ValueError(f"轨迹记录了 {len(rows)}/{steps} 步，须在整轮结束后评分")
    with (output / "decisions.jsonl").open() as stream:
        actions, waits, rejected = _validate_decisions(map(json.loads, stream), steps, horizon)

    native, geometric, heights = [], [], []
    elapsed = 0.0
    for step, (row, action) in enumerate(zip(rows, actions, strict=True), start=1):
        if int(row["step"]) != step or row["action_source"] != "gpt_direct":
            raise ValueError(f"第 {step} 步的步号或动作来源有误")
        recorded = [float(row[f"action_{i}"]) for i in range(7)]
        if not np.array_equal(recorded, action):
            raise ValueError(f"第 {step} 步的实际动作与决策不一致")
        time_s = float(row["elapsed_seconds"])
        z = float(row["cube_z_after"])
        clearance = float(row["object_bottom_clearance"])
        if time_s < elapsed or not all(map(math.isfinite, (time_s, z, clearance))):
            raise ValueError(f"第 {step} 步的时间或高度异常")
        elapsed = time_s
        heights.append(z)
        # robosuite Lift 用桌面高度加 4 cm 作严格上界比较。
        native.append(z > 0.8 + 0.04)
        geometric.append(clearance > 0.02)
        for field, expected in (("native_success", native[-1]), ("geometric_success", geometric[-1])):
            if row[field] not in (str(int(expected)), str(expected)):
                raise ValueError(f"第 {step} 步的 {field} 与高度不一致")

    result = {
        "policy": "gpt_direct",
        "episode_id": config.get("episode_id"),
        "steps": steps,
        "execution_horizon": horizon,
        "hold_rule_start_step": None,
        **_metrics(native, frequency),
        "peak_cube_height": max(heights),
        "peak_cube_height_step": heights.index(max(heights)) + 1,
        "geometric_metrics": _metrics(geometric, frequency),
    }
    performance = {
        "steps": steps,
        "simulation_seconds": steps / frequency,
        "elapsed_to_last_step_seconds": elapsed,
        "decision_count": len(waits),
        "invalid_attempts": rejected,
        "valid_submission_rate": len(waits) / (len(waits) + rejected),
        "total_wait_seconds": sum(waits),
        "mean_wait_seconds": sum(waits) / len(waits),
    }
    reports = {output / "result.json": result, output / "performance.json": performance}
    for path, data in reports.items():
        if path.exists() and json.loads(path.read_text()) != data:
            raise FileExistsError(f"原有报告与本次复算不一致，保留原文件 {path}")
    for path, data in reports.items():
        if not path.exists():
            with path.open("x") as stream:
                json.dump(data, stream, indent=2, allow_nan=False)
                stream.write("\n")
    return result, performance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="已完成的 episode_XXXX 目录")
    result, performance = score_episode(parser.parse_args().output)
    print(json.dumps({"result": result, "performance": performance}, indent=2))


if __name__ == "__main__":
    main()
