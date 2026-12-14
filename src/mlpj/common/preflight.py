"""两个任务共用的只读运行条件检查，不导入仿真框架。"""
import importlib.util
from pathlib import Path
import subprocess
import sys

from mlpj.common.paths import PROJECT_ROOT


def git(directory: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(directory), *args], text=True, stderr=subprocess.PIPE
    ).strip()


def checkout_head(path: Path) -> str:
    # 空子模块内 git rev-parse 会回退到上层仓库。
    if Path(git(path, "rev-parse", "--show-toplevel")).resolve() != path.resolve():
        raise ValueError(f"{path} 未初始化为独立检出")
    return git(path, "rev-parse", "HEAD")


class Report:
    def __init__(self, root: Path):
        self.errors = 0
        print(f"Python {sys.version.split()[0]}  {sys.executable}")
        self.check(root == PROJECT_ROOT == Path.cwd().resolve(),
                   f"mlpj 源码路径 {PROJECT_ROOT}，请在当前仓库根目录注册并运行")
        try:
            head = checkout_head(root)
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            self.check(False, f"需要 Git 检出和 HEAD 记录，{exc}")
        else:
            self.check(True, f"Git HEAD {head}")

    def check(self, passed: bool, description: str):
        print(f"[{'OK' if passed else 'FAIL'}] {description}")
        if not passed:
            self.errors += 1

    def packages(self, names: set[str]):
        for name in sorted(names):
            try:
                present = importlib.util.find_spec(name) is not None
            except (ImportError, ValueError, AttributeError):
                present = False
            self.check(present, f"Python 模块 {name}")

    def cuda(self):
        try:
            import torch
            available = torch.cuda.is_available()
        except Exception as exc:
            self.check(False, f"PyTorch CUDA 检查异常 {exc}")
        else:
            self.check(available, f"PyTorch {torch.__version__}，CUDA 可用性 {available}")

    def finish(self, reference: str) -> int:
        print(f"共 {self.errors} 项未通过。运行条件见 {reference}")
        return int(bool(self.errors))
