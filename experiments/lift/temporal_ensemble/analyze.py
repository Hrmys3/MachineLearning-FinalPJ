"""按初态配对比较同一份 Lift 权重开启时间集成前后的抬升与相邻动作差。"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def episode_metrics(folder, episode_id, settings):
    path = folder / f"episode_{episode_id:04d}"
    result = json.loads((path / "result.json").read_text())
    enabled = settings.get("temporal_ensemble", False)
    if (result["episode_id"] != episode_id or result.get("temporal_ensemble", False) != enabled
            or any(result[k] != settings[k] for k in ("steps", "policy", "execution_horizon", "initial_states"))):
        raise ValueError(f"结果与计划不符 {path}")
    with (path / "steps.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if [int(row["step"]) for row in rows] != list(range(1, result["steps"] + 1)):
        raise ValueError(f"轨迹不完整 {path}")
    source = "act_te" if enabled else "act"
    hold_start = result["hold_rule_start_step"]
    if hold_start is not None and (result["policy"] != "act_hold" or not 1 < hold_start <= len(rows)):
        raise ValueError(f"接管时间与协议不符 {path}")
    n_act = hold_start - 1 if hold_start is not None else len(rows)
    expected = [source] * n_act + ["hold_rule"] * (len(rows) - n_act)
    if [row["action_source"] for row in rows] != expected:
        raise ValueError(f"动作来源与协议不符 {path}")
    actions = np.array([[float(row[f"action_{j}"]) for j in range(7)] for row in rows])
    if not np.isfinite(actions).all():
        raise ValueError(f"轨迹含非有限动作 {path}")
    changes = np.linalg.norm(np.diff(actions, axis=0), axis=1)
    # 只取两端都是 ACT 的相邻步，排除接管瞬间的跨策略差值。
    return {
        "success_any": result["success_any"],
        "mean_delta_all": float(changes.mean()),
        "mean_delta_act": float(changes[:n_act - 1].mean()) if n_act > 1 else None,
    }


def compare(off, on):
    configs = [json.loads((folder / "config.json").read_text()) for folder in (off, on)]
    first, second = configs
    for key in ("checkpoint_sha256", "split", "splits_sha256", "random_set_sha256", "prediction_horizon"):
        if first[key] != second[key]:
            raise ValueError(f"两组配置不匹配 {key}")
    ids = first["episode_ids"]
    if not ids or len(set(ids)) != len(ids) or sorted(ids) != sorted(second["episode_ids"]):
        raise ValueError("两组初态编号不匹配或重复")
    settings = [config["parameters"]["eval"] for config in configs]
    if settings[0].get("temporal_ensemble", False) or not settings[1].get("temporal_ensemble", False):
        raise ValueError("--off 需关闭时间集成，--on 需开启")
    for key in ("initial_states", "policy", "steps", "control_freq", "execution_horizon",
                "hold_trigger_steps", "hold_trigger_height", "hold_position_gain", "hold_rotation_gain",
                "decoder_output_layer", "precision"):
        if settings[0][key] != settings[1][key]:
            raise ValueError(f"两组评测参数不匹配 {key}")
    output = {"n": len(ids), "split": first["split"], "policy": first["policy"]}
    successful = []
    for label, folder, params in zip(("off", "on"), (off, on), settings):
        rows = {i: episode_metrics(folder, i, params) for i in ids}
        lifted = {i for i in ids if rows[i]["success_any"]}
        successful.append(lifted)
        summary = {"success_any": len(lifted)}
        for key in ("mean_delta_all", "mean_delta_act"):
            values = [r[key] for r in rows.values() if r[key] is not None]
            summary[key] = float(np.mean(values)) if values else None
            summary[f"{key}_episodes"] = len(values)
        output[label] = summary
    output["only_off"] = sorted(successful[0] - successful[1])
    output["only_on"] = sorted(successful[1] - successful[0])
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--off", type=Path, required=True, help="关闭时间集成的批量评测目录")
    parser.add_argument("--on", type=Path, required=True, help="开启时间集成的批量评测目录")
    args = parser.parse_args()
    print(json.dumps(compare(args.off, args.on), indent=2))
