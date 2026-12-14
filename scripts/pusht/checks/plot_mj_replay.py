"""把已保存的开环位置、方向误差和覆盖率按动作编号对齐。"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CASES = ("05", "04", "09", "fixed92")
BLUE, RED, SLATE, GRID = "#006F70", "#C35330", "#203852", "#DCE4EA"


def plot(replay: Path, output: Path):
    if output.exists():
        raise FileExistsError(output)
    fig, axes = plt.subplots(3, len(CASES), figsize=(15, 8.1), sharex="col")
    fig.subplots_adjust(left=.068, right=.982, top=.794, bottom=.1, hspace=.25, wspace=.22)
    fig.text(.045, .945, "Push-T   /   Recorded commands in MuJoCo", fontsize=21,
             color=SLATE, weight="bold")
    fig.text(.045, .902, "Same commands, 25 Hz. Position and orientation errors use the recorded "
                         "Isaac Sim pose at each action. Dashed lines mark first movement.",
             fontsize=11, color=SLATE)
    for col, case in enumerate(CASES):
        root = replay / "calibrated" / case
        info = json.loads((root / "result.json").read_text())
        with (root / "steps.csv").open() as fp:
            steps = list(csv.DictReader(fp))
        x = np.arange(1, len(steps)+1)
        ref = info["reference"]
        for row, (field, heading) in enumerate((("xy_error_mm", "XY error  (mm)"),
                                                 ("rotation_error_deg", "Rotation error  (deg)"),
                                                 ("coverage", "Coverage  (%)"))):
            ax = axes[row, col]
            y = np.array([float(step[field]) for step in steps])
            if row == 0:
                title = {"05": "05    /    calibration", "fixed92": "Reconstructed 92"}.get(case, f"{case}    /    check")
                ax.set_title(title, color=SLATE, size=13, weight="bold", pad=13)
            if col == 0:
                ax.set_ylabel(heading, color=SLATE, size=11)
            if row == 2:
                ax.axhspan(80, 100, lw=0, facecolor="#E6F3E9")
                ax.axhline(80, color="#67A876", lw=1, alpha=.7)
                ax.plot(x, 100*np.array([float(s["reference_coverage"]) for s in steps]),
                        lw=1.8, color=RED, label="Isaac Sim record")
                ax.set_ylim(0, 100)
                ax.set_yticks([0, 40, 80, 100])
                ax.set_xlabel("Action", color=SLATE)
                y *= 100
            else:
                ax.set_ylim(0, 150 if row == 0 else 120)
            ax.plot(x, y, color=BLUE, lw=1.9, label="MuJoCo replay")
            ax.set_xlim(1, len(steps))
            ax.set_xticks(np.linspace(1, len(steps), 5).round().astype(int))
            ax.axvline(ref["first_move"], color=SLATE, ls="--", lw=1, alpha=.5)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=5, colors=SLATE, labelsize=9)
            ax.grid(axis="y", color=GRID, lw=.8)
            ax.set_axisbelow(True)
            ax.text(.96, .93 if row < 2 else .07, f"End  {y[-1]:.1f}" + ("%" if row == 2 else ""),
                    transform=ax.transAxes, va="top" if row < 2 else "bottom", ha="right",
                    color=BLUE, fontsize=10, weight="bold",
                    bbox=dict(boxstyle="round,pad=.19", fc="white", ec="none", alpha=.85))
    fig.legend(*axes[2, 0].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(.99, .99),
               frameon=False, ncol=2, labelcolor=SLATE)
    fig.savefig(output, dpi=152, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(args.replay, args.output)
