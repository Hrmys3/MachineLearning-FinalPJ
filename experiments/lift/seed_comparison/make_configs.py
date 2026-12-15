"""由仓库配置生成 PH50 的纯 ACT、保持开关和可选另训对照。"""

import argparse
from pathlib import Path

import yaml

from mlpj.lift.config import DEFAULT_CONFIG, load_config, set_training_output


def generate(output, base=DEFAULT_CONFIG, with_seed43=False):
    output.mkdir(parents=True, exist_ok=False)
    for seed in ([42, 43] if with_seed43 else [42]):
        for policy in ["act", "act_hold"]:
            for h in ([1, 2, 3, 5, 7, 10] if seed == 42 and policy == "act" else [2]):
                cfg = load_config(base)
                cfg["random_set"].update(path="data/lift/object_dev100_v1/box.hdf5",
                                         count=100, seed=20261103)
                cfg["model"].update(chunk_size=20, decoder_output_layer=0)
                cfg["train"].update(seed=seed, budget=50, updates=2000)
                set_training_output(cfg, output / f"train_s{seed}")
                cfg["eval"].update(initial_states="random", policy=policy, execution_horizon=h,
                                   steps=100, decoder_output_layer=0, phase_diagnostics=True,
                                   temporal_ensemble=False, episode_ids=None, episode_limit=None)
                if seed == 42:
                    cfg["eval"]["checkpoint"] = "outputs/lift/act_lift50_s42_v1/checkpoint.pt"
                cfg["performance"]["torch_threads"] = 1
                dest = output / f"s{seed}_{policy}_h{h}.yaml"
                dest.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
                load_config(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--with-seed43", action="store_true", help="增加自行训练种子 43 的配置")
    args = parser.parse_args()
    generate(args.output, args.base, args.with_seed43)
