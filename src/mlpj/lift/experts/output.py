"""旧脚本专家使用独立目录，采集的关节示范与 PH 主线分开。"""
import argparse
import os
from pathlib import Path


def prepare_output(name, *, collect=False):
    parser = argparse.ArgumentParser(description="Lift 脚本专家，输出目录必须为新目录")
    parser.add_argument("--output", type=Path, default=Path("outputs/lift/experts") / name)
    if collect:
        parser.add_argument("--data-dir", type=Path, default=Path("data/lift/lift_aligned_v1"),
                            help="新建的自采示范目录")
    args = parser.parse_args()
    paths = [args.output]
    if collect:
        paths.append(args.data_dir)
        if args.output.resolve() == args.data_dir.resolve():
            parser.error("--output 和 --data-dir 应为不同目录")
    for path in paths:
        if os.path.lexists(path):
            parser.error(f"{path} 已存在，请使用新目录")
    for path in paths:
        path.mkdir(parents=True, exist_ok=False)
    return args
