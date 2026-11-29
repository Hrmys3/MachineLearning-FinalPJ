"""从Push-T ACT的metrics.jsonl生成训练/验证曲线。"""

import json
import os
from pathlib import Path


def read_metrics(path):
    rows = []
    with Path(path).open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("kind") not in ("train", "valid20"):
                raise ValueError(f"line {line_number}: unknown metric kind")
            rows.append(row)
    if not any(row["kind"] == "valid20" for row in rows):
        raise ValueError("metrics.jsonl has no valid20 evaluation")
    return rows


def plot_metrics(metrics_path, output_path, best_update=None):
    """按日志重绘PNG；先写临时文件，再原子替换已存在的图。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = read_metrics(metrics_path)
    train = [row for row in rows if row["kind"] == "train"]
    valid = [row for row in rows if row["kind"] == "valid20"]
    selected = min(valid, key=lambda row: (row["l1"], row["update"]))
    if best_update is None:
        best_update = selected["update"]
    if best_update not in {row["update"] for row in valid}:
        raise ValueError("best_update is absent from validation logs")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for ax, (key, title) in zip(axes.flat, (("l1", "L1"), ("kl", "KL"),
                                                  ("loss", "Total loss"), ("grad_norm", "Gradient norm"))):
        if train:
            ax.plot([row["update"] for row in train], [row[key] for row in train],
                    label="train", linewidth=1, alpha=.75)
        if key != "grad_norm":
            ax.plot([row["update"] for row in valid], [row[key] for row in valid],
                    label="valid20", marker="o", markersize=3)
        ax.axvline(best_update, color="tab:red", linestyle="--", linewidth=1,
                   label=f"best checkpoint: {best_update}")
        ax.set(title=title, xlabel="optimizer updates")
        ax.grid(alpha=.2)
        ax.legend()
    fig.suptitle("Push-T ACT training and valid20 metrics")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.stem + ".tmp.png")
    try:
        fig.savefig(temporary, dpi=150)
        os.replace(temporary, output_path)
    finally:
        plt.close(fig)
        temporary.unlink(missing_ok=True)
    return {"best_update": best_update, "validation_points": len(valid),
            "training_points": len(train), "output": str(output_path)}
