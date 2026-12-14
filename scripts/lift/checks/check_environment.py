"""检查 Lift 源码、Python 依赖和 CUDA，可选核对原始输入路径。"""
import argparse
from pathlib import Path

from mlpj.common.preflight import Report

ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "train", "eval", "all"), default="all")
    parser.add_argument("--inputs", action="store_true", help="另检查完整实验需要的两套 Lift 原始输入")
    args = parser.parse_args()
    report = Report(ROOT)
    modules = {"numpy", "h5py", "yaml"}
    if args.stage in ("prepare", "all"):
        modules.update({"cv2", "pyarrow"})
    if args.stage in ("prepare", "eval", "all"):
        modules.update({"mujoco", "robosuite", "mink", "scipy"})
        print("此处不创建相机。请单独运行 scripts/lift/checks/test_lift_camera.py 验证 OpenGL。")
    if args.stage != "prepare":
        modules.update({"torchvision", "IPython"})
        act = ROOT / "third_party/lift/act_lift/detr"
        for name in ("main.py", "models/detr_vae.py", "models/backbone.py", "models/transformer.py"):
            report.check((act / name).is_file(), f"适配 ACT  {act / name}")
        report.cuda()
    if args.stage in ("eval", "all"):
        modules.add("PIL")
    report.packages(modules)
    if args.inputs:
        base = ROOT / "data/lift/robomimic_mt4_ph"
        for name in ("meta/info.json", "meta/robomimic_source_episodes.jsonl"):
            report.check((base / name).is_file(), f"社区数据 {base / name}")
        for name in ("meta/episodes", "data"):
            report.check(any((base / name).rglob("*.parquet")), f"轨迹表 {base / name}")
        report.check((base / "videos").is_dir(), f"示范视频 {base / 'videos'}")
        source = ROOT / "data/lift/robomimic_source/v1.5/lift/ph/demo_v15.hdf5"
        report.check(source.is_file(), f"官方源文件 {source}")
    return report.finish("env/lift/README.md 和 README.md 的 Lift 章节")


if __name__ == "__main__":
    raise SystemExit(main())
