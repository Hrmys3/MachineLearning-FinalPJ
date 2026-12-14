"""汇总只读观测下的预测漂移、教师偏差与单相机替换诊断。"""
import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np

from mlpj.pusht.mj_act_history import ROOT, digest, require
from mlpj.pusht.mj_act_metrics import (ARMS, HORIZONS, compare, errors, per_frame, pool_metrics)


def write_csv(file, rows):
    rows = list(rows)
    with file.open("x", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f}


def arm_choice(pred, qpos):
    # 仅描述从共同初态出发的预测幅度，不推断真实接触或成功。
    delta = abs(pred-qpos[:, None])
    strength = np.stack([delta[:, :, :6].mean((1, 2)), delta[:, :, 7:13].mean((1, 2))], axis=1)
    return strength


def draw(out, metrics, dev, fixed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    navy, green, orange, gray = "#14324a", "#007a75", "#c55025", "#636f7e"
    fig = plt.figure(figsize=(14, 8.2), facecolor="white")
    grid = fig.add_gridspec(2, 2, top=.80, bottom=.115, left=.08, right=.967, wspace=.22, hspace=.52)
    fig.text(.06, .932, "Push-T    /    How much do ACT predictions change with the camera feed?",
             weight="bold", fontsize=19, color=navy)
    fig.text(.06, .884, "Frozen train50 checkpoint    •    identical joint inputs    •    no rollout"
             "    •    absolute difference averaged over 12 arm joints, in milliradians",
             fontsize=11, color=gray)
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])]
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=navy, pad=6)
        ax.grid(axis="y", color="#dee6eb", linewidth=.75)
    a, b, c = axes
    keys = ("head", "right", "left", "right+left", "mujoco")
    x = np.arange(len(keys))
    for name, offset, color, label in (("dev", -.18, navy, "10 initial poses"),
                                        ("fixed92", .18, green, "373 expert frames")):
        v = [1000*metrics[name]["1"]["drift"][key]["arm_rad"] for key in keys]
        bars = a.bar(x+offset, v, width=.34, color=color, label=label)
        a.bar_label(bars, fmt="%.1f", fontsize=9, color=color, padding=3)
    a.set_xticks(x, ["Head", "Right wrist", "Left wrist", "Both wrists", "All views"])
    a.set_title("A    First action by views replaced", loc="left", color=navy, pad=15, weight="bold")
    a.legend(frameon=False, fontsize=9, ncol=2, loc="upper center")
    a.set_ylim(0, a.get_ylim()[1]*1.29)
    x = np.arange(10)
    values = np.stack([np.array([r["drift_mujoco_rad"] for r in dev if r["prefix"] == h])
                       for h in (1, 50)])*1000
    for v, col, label, offset in zip(values, (green, navy), ("First action", "50-step mean"), (-.18, .18)):
        b.bar(x+offset, v, width=.34, color=col, label=label)
    b.set_xticks(x, [f"{i:02d}" for i in x])
    b.set_ylim(0, values.max()*1.27)
    b.legend(frameon=False, fontsize=9, ncol=2, loc="upper center")
    b.set_title("B    All views replaced by development layout", loc="left", color=navy, pad=15, weight="bold")
    rows = [r for r in fixed if r["prefix"] == 1]
    for field, label, color in (("isaac_teacher_rad", "Isaac RGB vs teacher", navy),
                                 ("mujoco_teacher_rad", "MuJoCo RGB vs teacher", orange),
                                 ("drift_mujoco_rad", "MuJoCo vs Isaac", green)):
        v = np.array([r[field] for r in rows])*1000
        c.plot(np.arange(len(v))/25, v, lw=1.6, label=label, color=color)
    c.set_title("C    Reconstructed 92     /     first action at each expert frame",
                loc="left", color=navy, pad=13, weight="bold")
    c.set_xlim(0, (len(rows)-1)/25)
    c.set_ylim(0, c.get_ylim()[1]*1.21)
    c.set_xlabel("Expert time  (s)", color=navy)
    c.legend(frameon=False, fontsize=10, ncol=3, loc="upper center")
    fig.text(.08, .035, "Scores use recorded observations. Initial poses have no teacher labels."
             " The expert sequence was also used for appearance calibration.", color=gray, fontsize=10)
    fig.savefig(out/"overview.png", dpi=144)
    plt.close(fig)


def draw_layout(run, out, dev):
    """把同一初态的原始头相机视野与两臂预测幅度放在一起。"""
    import h5py
    import matplotlib.pyplot as plt
    import yaml
    from mlpj.pusht.mj_act_metrics import SWAPS
    params = yaml.safe_load((run/"parameters.yaml").read_text())
    pair = params["pairs"]["dev"]
    path = ROOT/pair["path"]/"pairs.h5"
    require(digest(path) == pair["pairs_sha256"], "开发图像已变化")
    q = dev["qpos"]
    all_views = dev["prediction"]
    arms = np.stack([arm_choice(all_views[:, j], q) for j in range(8)], axis=1)
    write_csv(out/"arm_amplitude.csv", (
        dict(layout=i, mask=j, views=SWAPS[j], left=arms[i, j, 0], right=arms[i, j, 1])
        for i in range(10) for j in range(8)))
    # 从 10 个开发布局中选整块平均漂移最大的例子，仅作事后说明。
    diff = abs(all_views[:, 7]-all_views[:, 0])[:, :, ARMS].mean((1, 2))
    i = int(diff.argmax())
    navy, green, orange = "#14324a", "#007a75", "#bf4c24"
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.6),
                           gridspec_kw={"height_ratios": [1.65, 1]})
    fig.subplots_adjust(left=.082, right=.96, bottom=.115, top=.799, hspace=.31, wspace=.17)
    fig.text(.063, .935, f"Layout {i:02d}    /    Which arm gets the larger command?",
             weight="bold", color=navy, fontsize=21)
    fig.text(.063, .889, "Same joint state, T and pad pose. Only the head image changes."
             " Both wrist views stay fixed at the Isaac Sim observation.", color=navy, fontsize=11)
    upper = max(abs(all_views[i, j]-q[i])[:, ARMS].reshape(50, 2, 6).mean(2).max() for j in (0, 1))
    with h5py.File(path) as f:
        for j, (key, label) in enumerate((("isaac_rgb", "Isaac Sim head"), ("mujoco_rgb", "MuJoCo head"))):
            top, bottom = ax[:, j]
            top.imshow(f[key][i, 0])
            top.set_axis_off()
            top.set_title(label, fontsize=14, weight="bold", pad=8, color=navy)
            delta = abs(all_views[i, j]-q[i])
            for part, color, side in ((slice(0, 6), green, "Left"), (slice(7, 13), orange, "Right")):
                v = delta[:, part].mean(1)
                bottom.plot(np.arange(1, 51), v, label=f"{side}   {v.mean():.3f} rad", color=color, lw=2.4)
            bottom.set_xlim(1, 50)
            bottom.set_xticks([1, 10, 20, 30, 40, 50])
            bottom.set_ylim(0, upper*1.25)
            bottom.set_xlabel("Predicted action index", color=navy)
            if not j:
                bottom.set_ylabel("Mean absolute change (rad)", color=navy)
            bottom.set_axisbelow(True)
            bottom.grid(axis="y", color="#dce5eb")
            bottom.spines[:].set_visible(False)
            bottom.tick_params(length=0, pad=4, colors=navy)
            bottom.legend(frameon=False, ncol=2, loc="upper left", fontsize=10)
    fig.text(.075, .028, "Largest 50-step drift among 10 initial poses. Lines average six joints per arm"
             " relative to the initial state. No actions were executed.", color=navy, fontsize=10)
    fig.savefig(out/f"layout_{i:02d}.png", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run, out = args.run, args.output
    status = json.loads((run/"status.json").read_text())
    require(status["ok"] and all(digest(run/k) == v for k, v in status["files"].items()),
            "预测未完成或校验失败")
    out.mkdir(parents=True, exist_ok=False)
    for p in (Path(__file__), ROOT/"src/mlpj/pusht/mj_act_metrics.py"):
        shutil.copy2(p, out/p.name)
    std = load(run/"stats.npz")["action_std"]
    dev, fixed = load(run/"dev.npz"), load(run/"fixed92.npz")
    baseline = load(run/"history.npz")["predictions"]
    p, x, y = fixed["prediction"], fixed["qpos"], fixed["target"]
    metrics = dict(dev=compare(dev["prediction"], std), fixed92=compare(p, std, x, y),
                   run_status_sha256=digest(run/"status.json"),
                   verification=json.loads((run/"history.json").read_text()),
                   within_isaac={})
    dev_rows = list(per_frame(dev["prediction"], std))
    fixed_rows = list(per_frame(p, std, x, y))
    write_csv(out/"fixed92.csv", fixed_rows)
    write_csv(out/"dev.csv", dev_rows)
    for h in HORIZONS:
        # 两份历史首帧单独推理。对 h5 的 50 步数据取本轮新预测，不冒充已发命令。
        metrics["within_isaac"][str(h)] = errors(baseline[:10, :h].reshape(-1, 14),
                                                baseline[10:, :h].reshape(-1, 14), std)
    choice = [arm_choice(dev["prediction"][:, j], dev["qpos"]) for j in (0, 7)]
    metrics["dev_amplitude"] = dict(isaac=choice[0].tolist(), mujoco=choice[1].tolist(),
                                    switched=np.flatnonzero(choice[0].argmax(1) != choice[1].argmax(1)).tolist())
    # 仅用实发命令和当帧状态定义关节变化较大的帧。两域对同一组样本评分。
    active = np.max(abs(x[:, ARMS] - y[:, ARMS]), axis=1) > .01
    metrics["first_action_active"] = {}
    for name, selected in (("active", active), ("small", ~active)):
        if np.any(selected):
            metrics["first_action_active"][name] = {
                key: errors(z[selected], y[selected], std) for key, z in
                (("isaac", p[:, 0, 0]), ("mujoco", p[:, 7, 0]), ("hold", x))}
    train = {}
    for path in sorted(run.glob("train_*.npz")):
        a = load(path)
        train[path.stem] = (a["prediction"], a["qpos"], a["target"])
    if train:
        metrics["train_pool"] = dict(frames=sum(len(e[1]) for e in train.values()),
                                     combined=pool_metrics(list(train.values()), std),
                                     per_episode={k: pool_metrics([v], std) for k, v in train.items()})
    (out/"summary.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    draw(out, metrics, dev_rows, fixed_rows)
    draw_layout(run, out, dev)
    for key in ("dev", "fixed92"):
        for h in ("1", "5", "50"):
            vals = metrics[key][h]
            print(key, h, "drift", {k: round(v["arm_rad"], 6) for k, v in vals["drift"].items()},
                  "teacher", {k: round(v["arm_rad"], 6) for k, v in vals.get("to_teacher", {}).items()})


if __name__ == "__main__":
    main()
