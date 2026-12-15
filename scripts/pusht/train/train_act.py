"""固定train20/train50与valid20的Push-T ACT训练入口。"""

import argparse
from pathlib import Path

from mlpj.pusht.decoder import add_decoder_argument
from mlpj.pusht.trainer import run_training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", choices=("train20", "train50"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    add_decoder_argument(parser, training=True)
    parser.add_argument("--gpu-uuid")
    parser.add_argument(
        "--max-existing-gpu-mib",
        type=int,
        default=9,
        help="existing GPU memory ceiling; increase only with explicit sharing authorization",
    )
    parser.add_argument("--max-existing-gpu-utilization", type=int, default=0)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--val-every", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--sampling-block-size",
        type=int,
        help="fixed sampling RNG grouping for equal-exposure batch comparisons",
    )
    parser.add_argument(
        "--validation-batch-size",
        type=int,
        help="fixed validation batch size; defaults to training batch size",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--action-representation", choices=("absolute", "residual"), default="absolute")
    parser.add_argument("--early-probability", type=float, default=0.0)
    parser.add_argument("--early-frames", type=int, default=10)
    parser.add_argument("--milestone-updates", type=int, nargs="*", default=[])
    parser.add_argument(
        "--stop-after-update",
        type=int,
        help="planned stage boundary; saves resumable state without changing total budget",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        help="trusted previous stage directory; requires identical data, source and training configuration",
    )
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.max_existing_gpu_mib < 0 or not 0 <= args.max_existing_gpu_utilization <= 100:
        parser.error("invalid existing GPU usage limits")
    if min(args.updates, args.val_every, args.batch_size, args.log_every) < 1:
        parser.error("updates, val-every, batch-size and log-every must be positive")
    if args.sampling_block_size is not None and (
        args.sampling_block_size < 1 or args.batch_size % args.sampling_block_size
    ):
        parser.error("batch-size must be a multiple of sampling-block-size")
    if args.validation_batch_size is not None and args.validation_batch_size < 1:
        parser.error("validation-batch-size must be positive")
    if args.stop_after_update is not None and not 1 <= args.stop_after_update <= args.updates:
        parser.error("stop-after-update must be within total updates")
    if any(i < 1 or i > args.updates for i in args.milestone_updates):
        parser.error("milestone updates must be within total updates")
    return run_training(args)


if __name__ == "__main__":
    raise SystemExit(main())
