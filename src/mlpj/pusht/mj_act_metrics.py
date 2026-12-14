"""离线动作误差。机器人臂使用 rad，夹爪保持原始归一化值。"""
import numpy as np

ARMS = np.r_[0:6, 7:13]
GRIPS = np.array([6, 13])
SWAPS = ("isaac", "head", "right", "head+right", "left", "head+left", "right+left", "mujoco")
HORIZONS = (1, 5, 50)


def windows(target, h):
    """相同索引开始的真实后续目标。尾窗用布尔索引屏蔽。"""
    if target.ndim != 2 or target.shape[1] != 14 or not len(target) or h not in HORIZONS:
        raise ValueError("目标或时间窗错误")
    ix = np.arange(len(target))[:, None] + np.arange(h)
    return target[np.minimum(ix, len(target)-1)], ix < len(target)


def errors(pred, ref, std):
    """输入为已去除填充、每行 14 维的原始物理量。"""
    if (pred.ndim != 2 or pred.shape[1] != 14 or len(pred) == 0 or pred.shape != ref.shape
            or np.shape(std) != (14,) or not (np.asarray(std) > 0).all()
            or not all(np.isfinite(x).all() for x in (pred, ref, std))):
        raise ValueError("输入数值或维数非法")
    delta = np.abs(pred.astype(np.float64) - ref)
    arm = delta[:, ARMS]
    grip = delta[:, GRIPS]
    return dict(slots=len(pred), norm_l1=float((delta/std).mean()),
                arm_rad=float(arm.mean()), arm_rmse_rad=float(np.sqrt((arm**2).mean())),
                arm_p95_rad=float(np.percentile(arm, 95)), arm_max_rad=float(arm.max()),
                left_rad=float(delta[:, :6].mean()), right_rad=float(delta[:, 7:13].mean()),
                gripper=float(grip.mean()), gripper_max=float(grip.max()),
                gripper_clipped_mae=float(np.abs(np.clip(pred[:, GRIPS], 0, 1) -
                                                  np.clip(ref[:, GRIPS], 0, 1)).mean()),
                gripper_oob_fraction=float(((pred[:, GRIPS] < 0)|(pred[:, GRIPS] > 1)).mean()))


def compare(p, std, q=None, target=None):
    """每帧 8 种图像组合。target 为空时各行是独立初态，不跨行拼目标。"""
    n = len(p)
    if p.shape != (n, 8, 50, 14) or not np.isfinite(p).all():
        raise ValueError("预测需要形状为 [N,8,50,14]")
    if target is not None and (target.shape != (n, 14) or np.shape(q) != target.shape):
        raise ValueError("状态和逐步目标形状不匹配")
    result = {}
    for h in HORIZONS:
        if target is not None:
            y, valid = windows(target, h)
            y = y[valid]
        else:
            valid = np.ones((n, h), bool)
        pred = [p[:, j, :h][valid] for j in range(8)]
        drift = {SWAPS[j]: errors(pred[j], pred[0], std) for j in range(1, 8)}
        row = {"drift": drift}
        if target is not None:
            e = {SWAPS[j]: errors(pred[j], y, std) for j in range(8)}
            repeated = np.broadcast_to(q[:, None], (n, h, 14))[valid]
            e["hold"] = errors(repeated, y, std)
            row["to_teacher"] = e
        result[str(h)] = row
    return result


def per_frame(p, std, q=None, target=None):
    """每一帧各算一次预测前缀误差。总体统计单独按有效槽位加权。"""
    for h in HORIZONS:
        if target is not None:
            y, keep = windows(target, h)
        else:
            keep = np.ones((len(p), h), bool)
        for i, valid in enumerate(keep):
            a = p[i, :, :h][:, valid].astype(float)
            d = abs(a-a[:1])
            row = dict(index=i, prefix=h, slots=int(valid.sum()),
                       drift_norm_l1=float((d[7]/std).mean()),
                       drift_gripper=float(d[7][:, GRIPS].mean()))
            for j in (1, 2, 4, 7):
                row[f"drift_{SWAPS[j]}_rad"] = float(d[j][:, ARMS].mean())
            if target is not None:
                truth = y[i, valid]
                for label, x in (("isaac", a[0]), ("mujoco", a[7]), ("hold", q[i])):
                    delta = abs(x-truth)
                    row[label+"_teacher_rad"] = float(delta[:, ARMS].mean())
                    row[label+"_teacher_norm_l1"] = float((delta/std).mean())
            yield row


def pool_metrics(episodes, std):
    """合并 5 个训练池源域诊断，先在每条示范内生成带掩码的窗口。"""
    result = {}
    for h in HORIZONS:
        predictions, labels, holds = [], [], []
        for pred, q, target in episodes:
            y, keep = windows(target, h)
            predictions.append(pred[:, :h][keep])
            labels.append(y[keep])
            holds.append(np.broadcast_to(q[:, None], y.shape)[keep])
        result[str(h)] = {label: errors(np.concatenate(items), np.concatenate(labels), std)
                          for label, items in (("isaac", predictions), ("hold", holds))}
    return result
