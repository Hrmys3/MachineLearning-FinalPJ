"""用本地示范训练固定划分 Push-T ACT，并用 best 评测全部开发布局 0–9。"""
import argparse
from pathlib import Path
import sys

from mlpj.common.experiment import Step, run_steps
from mlpj.pusht.decoder import add_decoder_argument
from mlpj.pusht.eval_batch import parse_args as parse_development


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_decoder_argument(parser, training=True)
    parser.add_argument("--output", type=Path, required=True, help="全新实验目录")
    parser.add_argument("--budget", choices=("train20", "train50"), required=True)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--val-every", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-python", default=sys.executable, help="默认使用当前训练环境的解释器")
    parser.add_argument("--policy-python", required=True)
    parser.add_argument("--sim-python", required=True)
    parser.add_argument("--train-gpu", help="训练 GPU UUID，默认与后续策略服务共用一张卡")
    parser.add_argument("--policy-gpu", required=True)
    parser.add_argument("--sim-gpu", required=True)
    parser.add_argument("--sim-index", type=int, required=True)
    parser.add_argument("--execution-horizon", type=int, default=50)
    parser.add_argument("--isolate-cuda", action="store_true", help="仅适用于物理仿真 GPU 0")
    parser.add_argument("--dry-run", action="store_true", help="仅打印计划，不运行检查或创建文件")
    args = parser.parse_args(argv)
    if min(args.updates, args.val_every, args.batch_size) < 1 or not 0 <= args.seed < 2**32:
        parser.error("更新次数、验证间隔和批量必须为正数，种子须为无符号 32 位整数")

    out = args.output
    train = str(out / "train")
    gpu = args.train_gpu or args.policy_gpu
    decoder = ["--decoder-output-layer", str(args.decoder_output_layer)]
    development = ["--checkpoint-dir", train, "--output", str(out / "development"),
                   *decoder,
                   "--policy-python", args.policy_python, "--sim-python", args.sim_python,
                   "--policy-gpu", args.policy_gpu, "--sim-gpu", args.sim_gpu,
                   "--sim-index", str(args.sim_index), "--execution-horizon", str(args.execution_horizon)]
    if args.isolate_cuda:
        development.append("--isolate-cuda")
    # 训练前按正式评测入口校验双卡选择、执行长度和隔离方式。
    parse_development(__doc__, final_test=False, argv=development)
    check = "scripts/pusht/checks/check_environment.py"
    steps = [
        Step("train_environment", [args.train_python, check, "--role", "train", "--gpu-uuid", gpu]),
        Step("policy_environment", [args.policy_python, check, "--role", "policy",
                                    "--gpu-uuid", args.policy_gpu]),
        Step("sim_environment", [args.sim_python, check, "--role", "sim", "--gpu-uuid", args.sim_gpu,
                                 "--sim-index", str(args.sim_index)] + (["--isolate-cuda"] if args.isolate_cuda else [])),
        Step("train", [args.train_python, "scripts/pusht/train/train_act.py",
                       *decoder,
                       "--budget", args.budget, "--updates", str(args.updates),
                       "--val-every", str(args.val_every), "--batch-size", str(args.batch_size),
                       "--seed", str(args.seed), "--gpu-uuid", gpu, "--output", train]),
        Step("development", [args.sim_python, "scripts/pusht/eval/eval_act_development.py", *development]),
    ]
    try:
        return run_steps(out, steps, dry_run=args.dry_run)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
