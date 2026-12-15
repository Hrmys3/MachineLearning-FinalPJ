"""固定初态批量评测；可选有限轮次模型复用/多worker，保留失败分母。"""

import json
import os
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import yaml

_SCRIPT_STARTED = time.perf_counter()
from contextlib import chdir

from mlpj.common.paths import PROJECT_ROOT as _PROJECT_ROOT
from mlpj.common.performance import HardwareMonitor
from mlpj.lift.eval.lift_protocol import (
    evaluation_ids,
    experiment_config,
    parse_args,
    record_training_settings,
)
from mlpj.lift.eval.make_eval_grid import make_grids


def lift_step_summary(results, field, n, control_freq):
    """仅对已观测抬升统计时延；失败/缺失不冒充最大步数。"""
    values = [r[field] for r in results if r.get(field) is not None]
    mean = statistics.mean(values) if values else None
    median = statistics.median(values) if values else None
    return {
        "observed": len(values),
        "not_observed_or_incomplete": n - len(values),
        "mean_steps": mean,
        "median_steps": median,
        "min_steps": min(values) if values else None,
        "max_steps": max(values) if values else None,
        "mean_seconds": mean / control_freq if mean is not None else None,
        "median_seconds": median / control_freq if median is not None else None,
    }


def metric_fields(settings):
    fields = ["success_any", "stable_native_success_10_steps", "success_final", "first_lift_hold_success"]
    if settings["metric_hold_seconds"] == 2.0:
        fields.append("first_lift_hold_2s_success")
    return fields


def summarize_results(results, settings, planned, *, geometric=False):
    """原生与几何指标共用计划分母。平均步数只针对有对应观测的回合。"""
    counts = {field: sum(bool(r[field]) for r in results) for field in metric_fields(settings)}
    states = ("success", "height_condition_lost", "insufficient_window", "no_confirmed_lift")
    latency = ["first_lift_step", "first_lift_confirmation_step"]
    if not geometric:
        latency.insert(0, "first_success_step")
    return {
        "completed": len(results),
        "counts": counts,
        "rates": {key: value / planned for key, value in counts.items()},
        "hold_status_counts": {
            state: sum(r["first_lift_hold_status"] == state for r in results) for state in states
        },
        "lift_latency": {
            field: lift_step_summary(results, field, planned, settings["control_freq"]) for field in latency
        },
    }


def write_metrics(root, settings, statuses, results, n):
    metrics = {
        "hold_required_seconds": settings["metric_hold_seconds"],
        "n": n,
        "attempted": len(statuses),
        "process_failures": sum(not s["completed"] for s in statuses),
        "worker_failures": len({s["worker_log"] for s in statuses if s["returncode"] != 0}),
        **summarize_results(results, settings, n),
    }
    geometric = [r["geometric_metrics"] for r in results if "geometric_metrics" in r]
    if geometric:
        metrics["geometric_metrics"] = {
            "protocol": "lowest point > table+0.02m",
            **summarize_results(geometric, settings, n, geometric=True),
        }
    (root / "metrics.json").write_text(json.dumps(metrics, indent=2))
    ordered = sorted(statuses, key=lambda status: status["episode_id"])
    (root / "process_status.json").write_text(json.dumps(ordered, indent=2))


def read_episode(path, episode_id, steps, settings):
    """同一 worker 可能在写后续结果时崩溃，按回合独立判定完整性。"""
    result = json.loads(path.read_text())
    if not isinstance(result, dict) or result.get("episode_id") != episode_id or result.get("steps") != steps:
        raise ValueError("结果编号或步数与计划不符")
    required = [*metric_fields(settings), "first_lift_hold_status"]
    records = [result]
    if "geometric_metrics" in result:
        records.append(result["geometric_metrics"])
    for record in records:
        if not isinstance(record, dict) or not all(key in record for key in required):
            raise ValueError("单轮结果缺少必要的评价字段")
    return result


def main():
    args = parse_args(batch=True)
    if args.output.exists():
        raise FileExistsError(f"{args.output} 已存在，请用 --output 指定新目录")
    ids = evaluation_ids(args)
    settings, perf, video = (args.settings[k] for k in ["eval", "performance", "video"])
    if settings["episode_limit"] is not None:
        ids = ids[: settings["episode_limit"]]
    config = experiment_config(args)
    import torch

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    prediction_horizon = checkpoint["model_args"]["num_queries"]
    if settings["execution_horizon"] > prediction_horizon:
        raise ValueError("执行长度不能超过checkpoint预测长度")
    if checkpoint["camera_names"] != ["agentview", "robot0_eye_in_hand"]:
        raise ValueError("checkpoint相机顺序不匹配")
    record_training_settings(args.settings, checkpoint)
    config.update(
        prediction_horizon=prediction_horizon,
        decoder_output_layer=settings["decoder_output_layer"],
        inference_image_size=checkpoint["image_size"],
        training_seed=checkpoint.get("training_seed", config["training_seed"]),
        episode_ids=ids,
    )
    del checkpoint
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "config.json").write_text(json.dumps(config, indent=2))
    frozen = args.output / "parameters.yaml"
    frozen.write_text(yaml.safe_dump(args.settings, sort_keys=False, allow_unicode=True))
    groups = [
        list(range(i, min(i + settings["episodes_per_worker"], len(ids))))
        for i in range(0, len(ids), settings["episodes_per_worker"])
    ]
    statuses, results, worker_times = [], [], []
    env = os.environ.copy()
    env.update(MUJOCO_GL=env.get("MUJOCO_GL", "glfw"), ACT_PRETRAINED="0", PYTHONUNBUFFERED="1")

    def launch(indices):
        command = [
            sys.executable,
            "-u",
            str(_PROJECT_ROOT / "scripts/lift/eval/eval_act_one.py"),
            "--worker-indices",
            ",".join(map(str, indices)),
            "--policy",
            args.policy,
            "--output",
            str(args.output),
            "--checkpoint",
            str(args.checkpoint),
            "--steps",
            str(args.steps),
            "--config",
            str(frozen),
            "--initial-states",
            args.initial_states,
        ]
        log_name = (
            f"episode_{ids[indices[0]]:04d}.log" if len(indices) == 1 else f"worker_{indices[0]:04d}.log"
        )
        start = time.perf_counter()
        with (args.output / log_name).open("w") as log:
            process = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        return indices, process.returncode, time.perf_counter() - start, log_name

    batch_start = time.perf_counter()
    with HardwareMonitor(
        args.output / "hardware.csv", perf["hardware_monitor_enabled"], perf["hardware_sample_seconds"]
    ):
        with ThreadPoolExecutor(max_workers=settings["num_workers"]) as pool:
            futures = [pool.submit(launch, indices) for indices in groups]
            for future in as_completed(futures):
                indices, returncode, elapsed, log_name = future.result()
                worker_times.append(elapsed)
                for index in indices:
                    episode_id = ids[index]
                    result_path = args.output / f"episode_{episode_id:04d}" / "result.json"
                    status = dict(
                        episode_id=episode_id,
                        returncode=returncode,
                        result_exists=result_path.exists(),
                        completed=False,
                        worker_log=log_name,
                    )
                    if status["result_exists"]:
                        try:
                            result = read_episode(result_path, episode_id, args.steps, settings)
                        except (OSError, ValueError) as exc:
                            status["result_error"] = str(exc)
                        else:
                            results.append(result)
                            status["completed"] = True
                    statuses.append(status)
                    print(status, flush=True)
                write_metrics(args.output, settings, statuses, results, len(ids))
        inference_seconds = time.perf_counter() - batch_start
        grid_start = time.perf_counter()
        grid_error = None
        if video["save_rollout"] and video["auto_make_grids"]:
            try:
                make_grids(args.output)
            except Exception as exc:
                grid_error = str(exc)
                (args.output / "grid_error.txt").write_text(grid_error)
        grid_seconds = time.perf_counter() - grid_start
    (args.output / "performance.json").write_text(
        json.dumps(
            {
                "kind": "batch",
                "parameters": args.settings,
                "episode_ids": ids,
                "planned": len(ids),
                "completed": len(results),
                "inference_batch_seconds": inference_seconds,
                "grid_seconds": grid_seconds,
                "completed_episodes_per_minute": len(results) * 60 / inference_seconds,
                "worker_wall_seconds": worker_times,
                "script_wall_seconds": time.perf_counter() - _SCRIPT_STARTED,
                "note": "inference_batch包含子进程启动、模型加载、环境、逐轮GIF；grid另列。",
            },
            indent=2,
        )
    )
    print("结果目录:", args.output.resolve())
    if grid_error or any(not s["completed"] or s["returncode"] != 0 for s in statuses):
        raise SystemExit(1)


if __name__ == "__main__":
    with chdir(_PROJECT_ROOT):
        main()
