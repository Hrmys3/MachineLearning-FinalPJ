"""从 Git 文件清单和已审核新增文件构建课程代码包，不收集缓存和运行结果。"""

import argparse
import hashlib
import posixpath
import re
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from mlpj.common.paths import PROJECT_ROOT as ROOT

ROBO = "third_party/pusht/RoboDojo"
PLAN = "experiments/pusht/act_prior_ablation_v1/FROZEN_PLAN.md"
PLAN_HASH = "c1e007b295052a147deb02aa7a3e0c13f3540d5f947b20ab8a695ef53477b920"
# 在新模块尚未提交时，显式允许它们进入包，避免整个工作区递归复制。
ADDITIONS = {
    "src/mlpj/pusht/trainer.py",
    "src/mlpj/pusht/policy_server.py",
    "tests/lift/test_data_entrypoints.py",
    "tests/lift/test_single_rollout.py",
    "tests/pusht/test_training_sources.py",
}
OMIT = {
    "src/mlpj/lift/eval/eval_act_logged.py",
    "scripts/lift/eval/eval_act_logged.py",
    "tests/lift/test_expert_entrypoints.py",
    "scripts/common/tools/export_course_code.py",
    "docs/lift/EXPERIMENT_SUMMARY.md",
    "docs/STRUCTURE_AUDIT.md",
}
PUSHT = {
    "fixed_layout92_act_v1",
    "fixed_layout92_expert_v1",
    "act_prior_ablation_v1",
    "first_push_v1",
    "home_recovery_v1",
    "retract_yaw_v1",
}
FILES = {
    "README.md",
    "pyproject.toml",
    "THIRD_PARTY_NOTICES.md",
    ".gitmodules",
    "data/lift/lift_act/act_source_commit.txt",
    "data/lift/lift_act/splits.json",
    "data/lift/lift_act/stats_train_20.json",
    "data/lift/lift_act/stats_train_50.json",
    "experiments/lift/h_compare_v1/analyze.py",
    "experiments/lift/object_types_failure_analysis_v1/analyze.py",
}


def git(*args):
    return subprocess.check_output(["git", *args], text=True, cwd=ROOT).strip()


def selected(name):
    if name in FILES:
        return True
    if (
        name in OMIT
        or name.endswith("/.gitkeep")
        or name.startswith(
            ("env/lift/snapshots/", "docs/course/", "scripts/lift/experts/", "src/mlpj/lift/experts/")
        )
    ):
        return False
    if name.startswith("experiments/pusht/"):
        return name.split("/")[2] in PUSHT and name.endswith((".py", ".sh", ".md"))
    if name.startswith(("src/", "scripts/", "tests/")):
        return name.endswith((".py", ".sh"))
    if name.startswith(("configs/", "docs/", "env/")):
        return name.endswith((".yaml", ".json", ".md", ".patch", ".txt"))
    return name.startswith("third_party/lift/act_lift/")


def read_files(base):
    tracked = git("ls-tree", "-rz", "--name-only", base).split("\0")
    names = {name for name in tracked if selected(name)} | ADDITIONS
    if not FILES <= names:
        raise ValueError(f"缺少必需文件 {FILES - names}")
    files = {}
    for name in sorted(names):
        path = ROOT / name
        if path.is_symlink() or path.resolve() != path:
            raise ValueError(f"代码包不跟随符号链接 {name}")
        files[name] = path.read_bytes()
    if hashlib.sha256(files[PLAN]).hexdigest() != PLAN_HASH:
        raise ValueError("冻结计划与运行器约定不符")
    return files


def adapt_docs(files):
    """仅在交付副本中说明开发文件、历史资料和未随包提供的外部输入。"""
    text = files["README.md"].decode()
    text = text.replace(
        "\n\n", "\n\n> 课程代码包请先读[使用说明](COURSE.md)，核对 Git 基线、外部依赖和文件校验值。\n\n", 1
    )
    text = (
        text[: text.index("请使用 Git 克隆")]
        + "请先按[使用说明](COURSE.md)准备 Git 检出。\n\n"
        + text[text.index("后续命令都在仓库根目录执行") :]
    )
    text = text[: text.index("### 可选的脚本专家")] + text[text.index("### 单物体跨类型评测") :]
    text = re.sub(r"^archive/.*\n|(?<=。)\[Lift 交接\].*$", "", text, flags=re.M)
    text = text.replace("环境要求与历史快照", "环境要求与兼容补丁").replace(
        "lift/pusht的小型实验记录", "分析脚本、控制器与冻结计划"
    )
    text = text.replace("这些大文件默认由 `.gitignore` 排除。", "请将大文件保留在本地。")
    files["README.md"] = text.encode()
    for name in list(files):
        if not name.endswith(".md") or not name.startswith(("docs/", "env/", "README.md")):
            continue
        text = files[name].decode()
        if name == "docs/REPOSITORY_LAYOUT.md":
            text = re.sub(r"^\| `(?:docs/course/|archive/).*\n|^早期目录迁移.*\n", "", text, flags=re.M)
            text = text.replace("评测、专家与检查", "评测与检查").replace("eval/experts/tools", "eval/tools")
        if name.startswith("env/"):
            text = re.sub(r"^`(?:lift/)?snapshots/`.*$", "历史依赖快照未随包提供。", text, flags=re.M)

        def adjust(match):
            label, target = match.groups()
            path = target.split("#")[0]
            if not path or "://" in path:
                return match[0]
            dest = posixpath.normpath(posixpath.join(posixpath.dirname(name), path))
            if dest in files or any(f.startswith(dest.rstrip("/") + "/") for f in files):
                return match[0]
            if dest.startswith(("experiments/", "outputs/")) or dest == "docs/lift/EXPERIMENT_SUMMARY.md":
                return f"{label}（外部资料 `{dest}`）"
            raise ValueError(f"{name} 引用了未收录的文件 {target}")

        files[name] = re.sub(r"\[([^\]\n]+)\]\(([^)\n ]+)\)", adjust, text).encode()


def export(output):
    base = git("rev-parse", "HEAD")
    robo = git("rev-parse", f"{base}:{ROBO}")
    files = read_files(base)
    template = (ROOT / "docs/course/PACKAGE_README.md.in").read_text(encoding="utf-8")
    files["COURSE.md"] = (
        template.replace("@BASE@", base).replace("@ROBO@", robo).replace("@ZIP@", output.name).encode()
    )
    adapt_docs(files)
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items())
    ).encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "x") as archive:
        for name, data in sorted(files.items()):
            entry = ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = (0o100755 if name.endswith(".sh") else 0o100644) << 16
            archive.writestr(entry, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    print(f"{output}  {len(files)} files  sha256={hashlib.sha256(output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="新建的 .zip 文件")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+\.zip", args.output.name):
        parser.error("输出文件名应为英文字母、数字、点、连字符或下划线组成的 .zip 名称")
    export(ROOT / args.output)
