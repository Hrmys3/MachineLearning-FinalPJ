"""从仓库根目录顺序运行各任务的独立入口，并保留阶段状态。"""
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import shlex
import subprocess

from mlpj.common.paths import PROJECT_ROOT


@dataclass
class Step:
    name: str
    argv: list[str]
    env: dict[str, str] = field(default_factory=dict)


def run_steps(output: Path, steps: list[Step], *, dry_run: bool, parameters_yaml: str | None = None) -> int:
    if Path.cwd().resolve() != PROJECT_ROOT:
        raise ValueError("请从当前 mlpj 对应的仓库根目录执行")
    if os.path.lexists(output):
        raise FileExistsError(f"输出目录已存在，请换用新目录 {output}")
    for step in steps:
        env = [f"{key}={value}" for key, value in step.env.items()]
        print(f"[{step.name}] {shlex.join([*env, *step.argv])}", flush=True)
    if dry_run:
        return 0

    output.mkdir(parents=True, exist_ok=False)
    if parameters_yaml is not None:
        (output / "parameters.yaml").write_text(parameters_yaml, encoding="utf-8")
    report = {"status": "running", "steps": [dict(asdict(s), status="pending") for s in steps]}

    def save():
        temp = output / "run.json.tmp"
        temp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temp.replace(output / "run.json")

    for step, record in zip(steps, report["steps"]):
        record["status"] = "running"
        save()
        print(f"正在执行 {step.name}", flush=True)
        try:
            result = subprocess.run(step.argv, cwd=PROJECT_ROOT, env={**os.environ, **step.env})
        except (OSError, KeyboardInterrupt) as exc:
            report["status"] = record["status"] = "failed"
            record["error"] = repr(exc)
            save()
            raise
        record["returncode"] = result.returncode
        if result.returncode:
            report["status"] = record["status"] = "failed"
            save()
            print(f"{step.name} 失败，后续阶段未执行。请检查 {output / 'run.json'}", flush=True)
            return result.returncode if result.returncode > 0 else 128 - result.returncode
        record["status"] = "completed"
    report["status"] = "completed"
    save()
    return 0
