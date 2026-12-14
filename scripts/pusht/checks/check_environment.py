"""只读检查 Push-T 子模块、设备与环境依赖。不会下载或修改资源。"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess

from mlpj.common.preflight import Report, checkout_head, git
from mlpj.pusht.decoder import decoder_source

ROOT = Path(__file__).resolve().parents[3]
ROBO = ROOT / "third_party/pusht/RoboDojo"


def check_submodule(report, parent, relative, path):
    try:
        expected = git(parent, "rev-parse", "--verify", f"HEAD:{relative}")
        actual = checkout_head(path)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        report.check(False, f"{relative} 未就绪，请检查递归子模块。{exc}")
        return False
    report.check(expected == actual, f"{relative} 当前 {actual}，仓库指定 {expected}")
    return expected == actual


def check_patch(report, path, name):
    patch = ROOT / "env/pusht" / name
    if not patch.is_file():
        report.check(False, f"缺少补丁 {patch}")
        return
    for reverse in (True, False):
        try:
            git(path, "apply", "--check", *(["--reverse"] if reverse else []), str(patch))
        except subprocess.CalledProcessError:
            continue
        report.check(reverse, f"{name} " + ("已应用" if reverse else "尚未应用，按文档在固定版本上应用"))
        return
    report.check(False, f"{name} 正反向检查均失败，请先检查本地修改与源码版本")


def check_sources(report, role, robo):
    if not check_submodule(report, ROOT, "third_party/pusht/RoboDojo", robo):
        return
    if check_submodule(report, robo, "XPolicyLab", robo / "XPolicyLab") and role != "sim":
        try:
            source = decoder_source(robo / "XPolicyLab")
        except (OSError, ValueError) as exc:
            report.check(False, f"无法确认 ACT Decoder 源码，{exc}")
        else:
            report.check(True, f"ACT Decoder 源码原生取 [{source['native_output_layer']}]，项目入口独立选层")
    if role in ("sim", "sources"):
        check_patch(report, robo, "robodojo-planner-device.patch")
        lab = robo / "third_party/IsaacLab"
        if check_submodule(report, robo, "third_party/IsaacLab", lab):
            check_patch(report, lab, "isaaclab-starlette.patch")
        check_submodule(report, robo, "third_party/curobo", robo / "third_party/curobo")


def check_assets(report, assets, group):
    if not assets.is_dir():
        report.check(False, f"仿真资产路径不可用 {assets}，请核对 Assets 链接")
        return
    for name in ("Robots/x5/ARX.usd", "Robots/x5/X5A.urdf",
                 "Room/Simple_Room_nolight/simple_room_nolight.usd",
                 "Object/RoboDojo/Geometry/camera_stand/00000/object.usd",
                 "Object/RoboDojo/Rigid/t/00000/object.usdz",
                 "Object/RoboDojo/Geometry/t_cushion/00000/object.usdz"):
        report.check((assets / name).is_file(), f"场景文件 {assets / name}")
    layouts = assets / "Eval_Layout/RoboDojo/arx_x5/0"
    ids = range(10) if group == "development" else range(10, 30)
    missing = [i for i in ids if not (layouts / f"push_T_{i}.json").is_file()]
    report.check(not missing, f"{group} 场景目录 {layouts}，缺少布局 {missing}")
    robot = (assets / "Robots/x5").resolve()
    try:
        import yaml
    except ImportError:
        report.check(False, "读取 X5 规划配置需要 PyYAML")
        return
    try:
        config = yaml.safe_load((robot / "curobo.yml").read_text())
        kinematics = config["robot_cfg"]["kinematics"]
        paths_ok = (Path(kinematics["asset_root_path"]).resolve() == robot and
                    Path(kinematics["urdf_path"]).resolve() == robot / "X5A.urdf")
    except (OSError, LookupError, TypeError, ValueError, yaml.YAMLError) as exc:
        report.check(False, f"无法读取本机 X5 规划配置 {exc}")
    else:
        report.check(paths_ok, f"curobo.yml 应指向当前 {robot}，迁移后请核对本机规划配置")


def check_device(report, uuid, index):
    if not shutil.which("nvidia-smi"):
        report.check(False, "未找到 nvidia-smi")
        return
    if not uuid:
        return
    try:
        row = subprocess.check_output(
            ["nvidia-smi", "-i", uuid, "--query-gpu=index,uuid", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.PIPE)
        actual_index, actual_uuid = (item.strip() for item in row.strip().split(","))
        match = uuid == actual_uuid and (index is None or index == int(actual_index))
        report.check(match, f"GPU {uuid}，实际设备 {row.strip()}，指定编号 {index}")
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        report.check(False, f"无法查询 GPU {uuid}，{exc}")


def check_video(report):
    try:
        encoders = subprocess.check_output(
            ["ffmpeg", "-hide_banner", "-encoders"], stderr=subprocess.PIPE, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as exc:
        report.check(False, f"无法查询 ffmpeg 编码器 {exc}")
        return
    report.check("libx264" in encoders.split(), "ffmpeg 提供仿真录像所需的 libx264 编码器")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=("sources", "train", "sim", "policy"), default="sources")
    parser.add_argument("--group", choices=("development", "final_test"), default="development",
                        help="仿真端需要的场景分组")
    parser.add_argument("--gpu-uuid", help="另核对目标 GPU 身份，不占用设备运行模型")
    parser.add_argument("--sim-index", type=int, help="与仿真 GPU UUID 配对的物理编号")
    parser.add_argument("--isolate-cuda", action="store_true", help="额外检查仿真 GPU 隔离所需的 vulkaninfo")
    args = parser.parse_args()
    if args.sim_index is not None and (args.role != "sim" or not args.gpu_uuid):
        parser.error("--sim-index 需配合 --role sim 和 --gpu-uuid 使用")
    if args.isolate_cuda and (args.role != "sim" or args.sim_index != 0):
        parser.error("--isolate-cuda 仅适用于 --role sim --sim-index 0")
    report = Report(ROOT)
    robo = Path(os.environ.get("PUSHT_ROBODOJO_ROOT", ROBO)).resolve() if args.role == "sim" else ROBO
    check_sources(report, args.role, robo)
    if args.role != "sources":
        packages = {"numpy", "yaml", "cv2", "h5py"}
        if args.role in ("train", "policy"):
            packages.update({"torchvision", "IPython", "packaging"})
        if args.role == "train":
            packages.add("matplotlib")
        else:
            packages.update({"msgpack", "msgpack_numpy", "pydantic", "websockets"})
        if args.role == "policy":
            packages.add("websockets.asyncio.server")
        if args.role in ("train", "policy"):
            try:
                import torch
                cache = Path(torch.hub.get_dir()) / "checkpoints/resnet18-f37072fd.pth"
                if args.role == "policy":
                    report.check(cache.is_file(), f"策略服务需要的 ResNet18 初始化缓存 {cache}")
                elif not cache.is_file():
                    print(f"未找到 {cache}，短训练需要提前准备，正式训练时上游可能联网获取。")
            except (ImportError, OSError) as exc:
                report.check(False, f"无法定位 torch 缓存 {exc}")
        if args.role == "sim":
            check_video(report)
            if args.isolate_cuda:
                report.check(shutil.which("vulkaninfo") is not None, "隔离模式需要 vulkaninfo")
            packages.update({"isaacsim", "isaaclab", "isaaclab_assets", "isaaclab_tasks",
                             "isaaclab_rl", "isaaclab_mimic", "curobo", "cuda.core",
                             "omegaconf", "shapely", "transforms3d", "PIL"})
            check_assets(report, robo / "Assets", args.group)
            print("未启动 Isaac Sim，Vulkan 渲染与相机需单独确认。")
        report.packages(packages)
        check_device(report, args.gpu_uuid, args.sim_index)
        report.cuda()
    print("该检查不读取训练示范或 ACT 实验权重。策略服务启动时核对权重与训练层。")
    return report.finish("README.md 的 Push-T 章节和 env/pusht/README.md")


if __name__ == "__main__":
    raise SystemExit(main())
