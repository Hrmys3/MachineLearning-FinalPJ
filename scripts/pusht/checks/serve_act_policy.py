"""仅监听本机回环地址的真实ACT有界回合诊断服务。"""

import argparse
from pathlib import Path

from mlpj.pusht.decoder import add_decoder_argument
from mlpj.pusht.policy_server import run_server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_decoder_argument(parser)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        choices=("best", "last"),
        default="last",
        help="select training checkpoint; last preserves diagnostic runs",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--max-existing-gpu-mib", type=int, default=9)
    parser.add_argument("--max-existing-gpu-utilization", type=int, default=0)
    parser.add_argument("--max-actions", type=int, default=1)
    parser.add_argument("--execution-horizon", type=int, default=50)
    parser.add_argument(
        "--evaluation", action="store_true", help="allow up to 600 actions and native early termination"
    )
    return run_server(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
