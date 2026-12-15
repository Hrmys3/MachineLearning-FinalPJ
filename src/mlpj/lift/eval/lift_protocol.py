"""Lift 保持协议；指标仅使用原生高度条件，不等同于接触稳定性。"""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from mlpj.lift.config import (
    add_decoder_argument,
    checkpoint_decoder_layer,
    load_config,
    validate_diagnostics,
    validate_temporal_ensemble,
)

SPLITS = Path("data/lift/lift_act/splits.json")


class FirstLiftMetric:
    """首次连续确认的抬升，回溯起点；确认/保持要求由配置决定。"""

    def __init__(self, confirmation_steps=10, hold_seconds=2.0, control_freq=20):
        self.confirmation_steps = confirmation_steps
        self.hold_steps = round(hold_seconds * control_freq)
        self.hold_seconds = hold_seconds
        self.control_freq = control_freq
        self.step = 0
        self.streak = 0
        self.start = None
        self.failure = None
        self.duration = 0

    def update(self, success):
        self.step += 1
        self.streak = self.streak + 1 if success else 0
        if self.start is None and self.streak >= self.confirmation_steps:
            self.start = self.step - self.confirmation_steps + 1
        if self.start is not None and self.failure is None:
            if success:
                self.duration = self.step - self.start + 1
            else:
                self.failure = self.step

    def result(self):
        passed = self.duration >= self.hold_steps
        status = (
            "success"
            if passed
            else "height_condition_lost"
            if self.failure is not None
            else "insufficient_window"
            if self.start is not None
            else "no_confirmed_lift"
        )
        return {
            "first_lift_step": self.start,
            "first_lift_confirmation_step": self.start + self.confirmation_steps - 1
            if self.start is not None
            else None,
            "first_lift_hold_success": passed,
            **({"first_lift_hold_2s_success": passed} if self.hold_seconds == 2.0 else {}),
            "hold_required_seconds": self.hold_seconds,
            "first_lift_hold_status": status,
            "first_lift_height_loss_step": self.failure,
            "first_lift_hold_steps": self.duration,
            "first_lift_hold_seconds": self.duration / self.control_freq,
        }


class HoldController:
    """固定切换时的世界系位姿，用当前 OSC 缩放逆变换生成增量动作。"""

    def __init__(self, position_gain=1.0, rotation_gain=1.0):
        self.position_gain = position_gain
        self.rotation_gain = rotation_gain
        self.position = None

    def activate(self, obs, controller):
        if (
            controller.name != "OSC_POSE"
            or controller.input_type != "delta"
            or controller.input_ref_frame != "world"
            or controller.impedance_mode != "fixed"
        ):
            raise ValueError("保持规则只支持 fixed/world/delta OSC_POSE")
        self.position = obs["robot0_eef_pos"].copy()
        self.quaternion = obs["robot0_eef_quat"].copy()
        self.rotation = Rotation.from_quat(self.quaternion)
        self.controller = controller
        # 反馈误差以当前实际位姿为基准，不能累加到上一个目标。
        controller.set_goal_update_mode("achieved")

    def action(self, obs):
        delta = np.concatenate(
            [
                self.position_gain * (self.position - obs["robot0_eef_pos"]),
                self.rotation_gain
                * (self.rotation * Rotation.from_quat(obs["robot0_eef_quat"]).inv()).as_rotvec(),
            ]
        )
        c = self.controller
        lower, upper = np.asarray(c.output_min), np.asarray(c.output_max)
        if np.any(upper <= lower):
            raise ValueError("OSC 输出缩放范围无效")
        normalized = (delta - lower) / (upper - lower) * (c.input_max - c.input_min) + c.input_min
        return np.r_[np.clip(normalized, c.input_min, c.input_max), 1.0]


def parse_args(batch=False):
    parser = argparse.ArgumentParser(description="ACT Lift 验证；act_hold 使用物体真值触发规则保持")
    parser.add_argument("--config", type=Path, default=Path("configs/lift/default.yaml"))
    parser.add_argument(
        "--initial-states", choices=["random", "valid", "heldout"],
        help="random 固定随机开发集，valid 验证示范初态，heldout 保留测试示范初态（不用于调参）",
    )
    parser.add_argument("--policy", choices=["act", "act_hold"])
    parser.add_argument("--output", type=Path, required=True, help="独立实验目录，不复用已有逐轮目录")
    parser.add_argument("--checkpoint", type=Path, default=None)
    add_decoder_argument(parser, evaluating=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument(
        "--execution-horizon",
        type=int,
        help="每次预测后执行的动作步数H；覆盖YAML，须为正整数且不超过checkpoint预测长度K",
    )
    parser.add_argument("--episode-ids", help="初态编号列表，如11,56；不能与episode_limit同时使用")
    parser.add_argument(
        "--temporal-ensemble", action=argparse.BooleanOptionalAction,
        help="对覆盖同一控制步的 ACT 预测加权平均，默认关闭",
    )
    parser.add_argument("--te-window", dest="temporal_ensemble_window", type=int, metavar="W",
                        help="保留最近 W 个预测块")
    parser.add_argument("--te-m", dest="temporal_ensemble_m", type=float, metavar="M",
                        help="指数衰减系数，0 表示等权")
    parser.add_argument("--te-gripper", dest="temporal_ensemble_gripper", choices=["average", "latest"],
                        help="夹爪指令参与平均或取最新块")
    parser.add_argument(
        "--phase-diagnostics",
        action="store_true",
        default=None,
        help="记录完整预测块、姿态与步末接触；覆盖eval.phase_diagnostics",
    )
    if not batch:
        parser.add_argument("--worker-indices", help="内部：同一worker顺序评测的索引列表")
        parser.add_argument("--index", type=int, default=int(os.environ.get("EVAL_INDEX", "0")))
    args = parser.parse_args()
    args.settings = load_config(args.config)
    e = args.settings["eval"]
    for name in [
        "policy",
        "steps",
        "checkpoint",
        "initial_states",
        "execution_horizon",
        "decoder_output_layer",
        "temporal_ensemble",
        "temporal_ensemble_window",
        "temporal_ensemble_m",
        "temporal_ensemble_gripper",
    ]:
        value = getattr(args, name)
        key = name
        if value is not None:
            e[key] = str(value) if isinstance(value, Path) else value
        else:
            setattr(args, name, Path(e[key]) if name == "checkpoint" else e[key])
    if args.episode_ids is not None:
        try:
            e["episode_ids"] = [int(i) for i in args.episode_ids.split(",")]
        except ValueError:
            parser.error("--episode-ids须为逗号分隔整数")
    if args.phase_diagnostics is not None:
        e["phase_diagnostics"] = args.phase_diagnostics
    try:
        validate_diagnostics(e)
        validate_temporal_ensemble(e)
    except ValueError as exc:
        parser.error(str(exc))
    if e["execution_horizon"] <= 0:
        parser.error("--execution-horizon 须为正整数")
    if not batch and args.index < 0:
        parser.error("--index 须为非负整数")
    if args.steps < round(e["metric_hold_seconds"] * 20):
        parser.error("推理步数少于保持评价所需步数")
    return args


def record_training_settings(settings, checkpoint):
    """用权重自带的训练信息补全评测副本，评测协议仍由当前 YAML / CLI 决定。"""
    layer = checkpoint_decoder_layer(checkpoint, settings["eval"].get("decoder_output_layer"))
    settings["model"]["decoder_output_layer"] = settings["eval"]["decoder_output_layer"] = layer
    train = settings["train"]
    recorded = checkpoint.get("parameters", {}).get("train", {})
    train.update({key: recorded[key] for key in train if key in recorded})
    ids = checkpoint.get("train_episode_ids")
    if settings["eval"].get("initial_states") == "heldout":
        splits = json.loads(SPLITS.read_text())
        stats_ids = checkpoint.get("stats", {}).get("episode_ids")
        if ids is None or len(ids) not in (20, 50) or stats_ids is None:
            raise ValueError("保留集评测需要权重内的训练和归一化示范编号")
        if set(ids) != set(splits[f"train_{len(ids)}"]) or set(ids).intersection(splits["heldout"]):
            raise ValueError("训练示范与固定划分不符，不能评测保留集")
    if ids is not None and len(ids) in (20, 50):
        if len(set(ids)) != len(ids) or list(checkpoint.get("stats", {}).get("episode_ids", ids)) != list(
            ids
        ):
            raise ValueError("checkpoint 训练示范编号重复或与归一化统计量不匹配")
        train["budget"] = len(ids)
    if "training_seed" in checkpoint:
        train["seed"] = checkpoint["training_seed"]
    if "pretrained_backbone" in checkpoint:
        train["pretrained_backbone"] = checkpoint["pretrained_backbone"]


def experiment_config(args):
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"未找到 {args.checkpoint}，请先训练模型或通过 --checkpoint 指定已有权重")
    digest = hashlib.sha256()
    with args.checkpoint.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return {
        "policy": args.policy,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": digest.hexdigest(),
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--porcelain"], text=True),
        "split": "random_development" if args.initial_states == "random" else args.initial_states,
        "parameters": args.settings,
        "random_set_sha256": hashlib.sha256(
            Path(args.settings["random_set"]["path"]).read_bytes()
        ).hexdigest()
        if args.initial_states == "random"
        else None,
        "splits_sha256": hashlib.sha256(SPLITS.read_bytes()).hexdigest(),
        "training_seed": 42
        if digest.hexdigest() == "3732458e0391ce32c1d3298f1408d0eeeeefce83ceb51164f40e9c160b2b3241"
        else None,
        "evaluation_source_snapshot": {
            str(path): path.read_text()
            for path in sorted(
                [
                    *Path("scripts/lift/eval").glob("*.py"),
                    *Path("src/mlpj/lift/eval").glob("*.py"),
                    Path("src/mlpj/lift/config.py"),
                    Path("src/mlpj/lift/object_variants.py"),
                    *Path("src/mlpj/common").glob("*.py"),
                ]
            )
        },
        "control_freq": args.settings["eval"]["control_freq"],
        "prediction_horizon": "from checkpoint model_args.num_queries",
        "execution_horizon": args.settings["eval"]["execution_horizon"],
        "rollout_steps": args.steps,
        "lift_confirmation_steps": args.settings["eval"]["metric_confirmation_steps"],
        "hold_required_steps": round(args.settings["eval"]["metric_hold_seconds"] * 20),
        "hold_metric": "first confirmed lift, backdated start; strict native height; no retry; confirmation included",
        "hold_trigger": "configured object-height ground truth" if args.policy == "act_hold" else None,
        "hold_rule": "fixed world eef pose feedback, closed gripper, no return to ACT"
        if args.policy == "act_hold"
        else None,
    }


def evaluation_ids(args):
    if args.initial_states in ("valid", "heldout"):
        splits = json.loads(SPLITS.read_text())
        available = splits[args.initial_states]
        if args.initial_states == "heldout":
            heldout = set(available)
            if len(available) != 20 or len(heldout) != 20 or heldout.intersection(splits["valid"] + splits["train_pool"]):
                raise ValueError("保留集应包含 20 个独立于训练和验证的示范初态")
        return select_episode_ids(available, args.settings["eval"])
    import h5py

    path = Path(args.settings["random_set"]["path"])
    if not (path.is_file() and path.with_suffix(".json").is_file()):
        raise FileNotFoundError(f"缺少随机集 {path} 或同名 JSON 清单，请先准备固定初态")
    manifest = json.loads(path.with_suffix(".json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["sha256"]:
        raise ValueError("随机集校验值不匹配")
    with h5py.File(path) as f:
        count = len(f["states"])
        seed = f.attrs["generation_seed"]
    spec = args.settings["random_set"]
    if not (count == manifest["count"] == spec["count"] and seed == manifest["seed"] == spec["seed"]):
        raise ValueError("配置数量/种子与已冻结随机集不符；请生成新的数据集版本")
    return select_episode_ids(list(range(count)), args.settings["eval"])


def select_episode_ids(available, settings):
    selected = settings.get("episode_ids")
    if selected is None:
        return available
    if not set(selected) <= set(available):
        raise ValueError("episode_ids含不属于当前初态集的编号")
    return list(selected)
