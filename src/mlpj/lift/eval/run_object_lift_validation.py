"""方块/圆柱/球的零样本开发评测；每类独立模型XML、相同配对初态。"""

import argparse
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import chdir
from copy import deepcopy
from pathlib import Path

import yaml

from mlpj.common.paths import PROJECT_ROOT
from mlpj.lift.config import DEFAULT_CONFIG, add_decoder_argument, load_config
from mlpj.lift.eval.lift_protocol import evaluation_ids, record_training_settings

HISTORICAL_CONFIG = Path("outputs/lift/act_lift50_s42_h2_random100_v1/parameters.yaml")
HISTORICAL_SHA256 = "b990a45c2b664f6686e70af5e9ac80248f67b792fc05e589ae86f3f24b351fe8"


def protocol_config(args):
    """默认复核原权重，显式指定 checkpoint 时为自训模型创建独立的 H=2 评测。"""
    historical = args.checkpoint is None
    base = load_config(args.config or (HISTORICAL_CONFIG if historical else DEFAULT_CONFIG))
    settings = base["eval"]
    if getattr(args, "decoder_output_layer", None) is not None:
        settings["decoder_output_layer"] = args.decoder_output_layer
    path = args.checkpoint or Path(settings["checkpoint"])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if historical and (
        digest != HISTORICAL_SHA256 or settings["execution_horizon"] != 2 or settings["steps"] != 100
    ):
        raise ValueError("历史复核要求原始 H=2、100 步配置和已知权重。自训模型请显式指定 --checkpoint")
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if len(checkpoint.get("train_episode_ids", [])) != 50:
        raise ValueError("本对照要求使用 50 条示范的 ACT checkpoint")
    record_training_settings(base, checkpoint)
    settings.update(checkpoint=str(path), execution_horizon=2, steps=100)
    if (
        base["random_set"]["count"] != 100
        or settings["metric_confirmation_steps"] != 10
        or settings["metric_hold_seconds"] != 2
    ):
        raise ValueError("跨物体对照及分析要求每类 100 个初态，连续确认 10 步，保持 2 秒")
    settings.update(
        initial_states="random",
        policy="act_hold",
        phase_diagnostics=True,
        episode_ids=[0] if args.smoke else None,
        episode_limit=None,
    )
    base["performance"]["torch_threads"] = 1
    return base, digest


def paired_configs(base, sets):
    """启动任何 worker 前，先核对三种形状是否来自同一份冻结初态。"""
    kinds = ["box", "cylinder", "sphere"]
    configs = {}
    sources = set()
    for kind in kinds:
        config = deepcopy(base)
        config["random_set"]["path"] = str(sets / f"{kind}.hdf5")
        evaluation_ids(argparse.Namespace(initial_states="random", settings=config))
        manifest = json.loads((sets / f"{kind}.json").read_text())
        if manifest["object_variant"]["kind"] != kind:
            raise ValueError(f"{kind} 初态清单物体类型不匹配")
        sources.add(manifest["source_sha256"])
        configs[kind] = config
    if len(sources) != 1:
        raise ValueError("三类初态须由同一份原始随机集生成")
    return configs, next(iter(sources))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, help="可指定配置副本。自训模式默认读 configs/lift/default.yaml")
    p.add_argument("--checkpoint", type=Path, help="显式评测自训的 50 条示范权重。省略时复核历史 H=2 权重")
    add_decoder_argument(p, evaluating=True)
    p.add_argument("--sets", type=Path, default=Path("data/lift/object_dev100_v1"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true", help="仅每类初态0；独立输出，不当作完整结果")
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(f"{args.output} 已存在，请用 --output 选择新目录")
    base, digest = protocol_config(args)
    configs, source_sha = paired_configs(base, args.sets)
    jobs = []
    args.output.mkdir(parents=True, exist_ok=False)
    for kind, config in configs.items():
        path = args.output / f"{kind}.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        jobs.append((kind, path))
    (args.output / "protocol.json").write_text(
        json.dumps(
            dict(
                smoke=args.smoke,
                decoder_output_layer=base["eval"]["decoder_output_layer"],
                historical_checkpoint_check=args.checkpoint is None,
                checkpoint_sha256=digest,
                source_sha256=source_sha,
                geometry_manifest_paths=[str(args.sets / f"{k}.json") for k in configs],
                planned_per_type=1 if args.smoke else 100,
                maximum_global_workers=3 * base["eval"]["num_workers"],
                common_changes="torch_threads=1, phase_diagnostics=true, H=2, steps=100, policy=act_hold",
                note="zero-shot development, one object/episode, no training; native center threshold retained, geometric metric supplemental",
            ),
            indent=2,
        )
    )

    def launch(job):
        kind, config = job
        with (args.output / f"{kind}.log").open("w") as log:
            process = subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "scripts/lift/eval/run_act_validation.py",
                    "--config",
                    str(config),
                    "--output",
                    str(args.output / kind),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        return kind, process.returncode

    with ThreadPoolExecutor(max_workers=3) as pool:
        statuses = dict(pool.map(launch, jobs))
    summary = {}
    for kind in configs:
        path = args.output / kind / "metrics.json"
        summary[kind] = dict(
            returncode=statuses[kind], metrics=json.loads(path.read_text()) if path.exists() else None
        )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    if any(statuses.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    with chdir(PROJECT_ROOT):
        main()
