"""从本地 PH 示范开始，准备 Lift 数据、训练 ACT 并执行开发评测。"""
import argparse
import os
from pathlib import Path
import sys

import yaml

from mlpj.common.experiment import Step, run_steps
from mlpj.lift.config import (
    DEFAULT_CONFIG, add_decoder_argument, load_config, set_training_decoder, set_training_output,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="全新实验目录")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--budget", type=int, choices=(20, 50))
    add_decoder_argument(parser)
    parser.add_argument("--policy", choices=("act", "act_hold"))
    parser.add_argument("--execution-horizon", type=int)
    parser.add_argument("--dry-run", action="store_true", help="仅解析配置、打印计划，不创建文件")
    args = parser.parse_args(argv)
    out = args.output
    train = out / "train"
    frozen = str(out / "parameters.yaml")
    try:
        if args.config.suffix.lower() not in (".yaml", ".yml"):
            parser.error("新实验请使用 YAML 配置")
        settings = load_config(args.config)
        set_training_decoder(settings, args.decoder_output_layer)
        layer = str(settings["model"]["decoder_output_layer"])
        set_training_output(settings, train)
        t, e = settings["train"], settings["eval"]
        if args.budget is not None:
            t["budget"] = args.budget
        if args.policy is not None:
            e["policy"] = args.policy
        if args.execution_horizon is not None:
            e["execution_horizon"] = args.execution_horizon
        if not 1 <= e["execution_horizon"] <= settings["model"]["chunk_size"]:
            parser.error("执行长度 H 须在 1 到预测长度 K 之间")
        pretrained = os.environ.get("ACT_PRETRAINED", "1" if t["pretrained_backbone"] else "0")
        if pretrained not in ("0", "1"):
            parser.error("ACT_PRETRAINED 仅支持 0 或 1")
        t["pretrained_backbone"] = pretrained == "1"
        print(f"配置 {args.config}，初态 {e['initial_states']}，更新 {t['updates']} 次")
        py = sys.executable
        steps = [
            Step("environment", [py, "scripts/lift/checks/check_environment.py", "--inputs"]),
            Step("splits", [py, "scripts/lift/data/prepare_lift_splits.py"]),
            Step("cache", [py, "scripts/lift/data/cache_lift_data.py"]),
        ]
        if e["initial_states"] == "random":
            steps.append(Step("states", [py, "scripts/lift/data/prepare_random_lift_states.py",
                                         "--config", frozen, "--reuse-existing"]))
        steps.extend([
            Step("train", [py, "scripts/lift/train/train_act_lift.py", "--config", frozen,
                           "--budget", str(t["budget"]), "--output", str(train),
                           "--decoder-output-layer", layer],
                 {"ACT_PRETRAINED": pretrained}),
            Step("eval", [py, "scripts/lift/eval/run_act_validation.py",
                          "--config", str(train / "parameters.yaml"), "--checkpoint", e["checkpoint"],
                          "--policy", e["policy"], "--execution-horizon", str(e["execution_horizon"]),
                          "--decoder-output-layer", layer,
                          "--output", str(out / "eval")],
                 {"ACT_PRETRAINED": "0", "MUJOCO_GL": os.environ.get("MUJOCO_GL", "glfw")}),
        ])
        return run_steps(out, steps, dry_run=args.dry_run,
                         parameters_yaml=yaml.safe_dump(settings, sort_keys=False, allow_unicode=True))
    except (OSError, ValueError, KeyError, yaml.YAMLError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
