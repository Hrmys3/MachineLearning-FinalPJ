"""生成并逐条恢复校验固定随机开发初态集，不执行策略、不筛选成功样本。"""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess

import h5py
import numpy as np

from mlpj.common import paths
from mlpj.lift.config import DEFAULT_CONFIG, load_config

SOURCE = Path("data/lift/robomimic_source/v1.5/lift/ph/demo_v15.hdf5")


def reuse_existing(output: Path, config: dict, *, reuse: bool) -> bool:
    """只有初态和清单都不存在时才允许生成，已有文件必须成对校验。"""
    manifest = output.with_suffix(".json")
    if not any(path.exists() or path.is_symlink() for path in (output, manifest)):
        return False
    if not reuse:
        raise FileExistsError(f"{output} 或清单已存在，请使用 --reuse-existing 校验复用或另选路径")
    if not (output.is_file() and manifest.is_file()):
        raise FileNotFoundError(f"随机集及清单须同时存在，不能覆盖或补写 {output}、{manifest}")

    from mlpj.lift.eval.lift_protocol import evaluation_ids

    # 评测校验使用实际路径，清单里的原始配置仍保留仓库相对路径。
    settings = {**config, "random_set": {**config["random_set"], "path": str(output)}}
    evaluation_ids(argparse.Namespace(initial_states="random", settings=settings))
    print(f"Verified existing: {output}, {manifest}")
    return True


def make_environment(metadata: dict, seed: int):
    import robosuite as suite

    kwargs = metadata["env_kwargs"].copy()
    kwargs.update(
        use_camera_obs=False,
        has_renderer=False,
        has_offscreen_renderer=False,
        lite_physics=False,
        hard_reset=False,
    )
    # 先设主种子再构建环境，保持原来的模型初始化顺序。
    np.random.seed(seed)
    return suite.make(metadata["env_name"], **kwargs)


def sample_states(env, seed: int, count: int) -> dict[str, np.ndarray]:
    """每个随机初态编号对应一次原生 reset，与 PH 示范编号相互独立。"""
    seeds = np.random.default_rng(seed).choice(2**31, size=count, replace=False)
    states, cube_positions, eef_positions = [], [], []
    for index, episode_seed in enumerate(seeds):
        np.random.seed(int(episode_seed))
        obs = env.reset()
        state = env.sim.get_state().flatten().copy()
        if not np.isfinite(state).all() or env._check_success():
            raise ValueError(f"随机初态 {index} 包含非有限值或已达到成功条件")
        states.append(state)
        cube_positions.append(obs["cube_pos"].copy())
        eef_positions.append(obs["robot0_eef_pos"].copy())

    if len(np.unique(states, axis=0)) != count:
        raise ValueError("随机初态存在重复，停止生成")
    return {
        "states": np.asarray(states),
        "seeds": seeds,
        "cube_positions": np.asarray(cube_positions),
        "eef_positions": np.asarray(eef_positions),
    }


def verify_restoration(env, xml: str, samples: dict[str, np.ndarray]) -> None:
    """重建模型后逐个恢复初态，同时核对仿真状态和观测中的方块位置。"""
    env.reset_from_xml_string(env.edit_model_xml(xml))
    pairs = zip(samples["states"], samples["cube_positions"], strict=True)
    for index, (state, cube) in enumerate(pairs):
        env.sim.reset()
        env.sim.set_state_from_flattened(state)
        env.sim.forward()
        # 机器人复位会改变仿真状态，先同步控制器，再写回冻结状态。
        env.robots[0].reset(deterministic=True)
        env.sim.set_state_from_flattened(state)
        env.sim.forward()
        env._update_observables(force=True)
        if not np.allclose(env.sim.get_state().flatten(), state, atol=1e-12, rtol=0):
            raise ValueError(f"随机初态 {index} 恢复后仿真状态不一致")
        if not np.allclose(env._get_observations()["cube_pos"], cube, atol=1e-12, rtol=0):
            raise ValueError(f"随机初态 {index} 恢复后方块位置不一致")


def save_states(
    output: Path, config: dict, metadata: dict, xml: str, samples: dict[str, np.ndarray],
) -> None:
    spec = config["random_set"]
    count = len(samples["states"])
    info = {
        "path": str(Path(spec["path"])),
        "count": count,
        "seed": spec["seed"],
        "episode_ids": list(range(count)),
        "purpose": "development, not independent final test",
        "distribution": (
            "fixed model sampled once with master seed; native Lift reset: "
            "cube xy in [-0.03,0.03]m, yaw in [0,2pi); source robot initialization noise"
        ),
        "source": str(SOURCE),
        "env_args": metadata,
        "code_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=paths.PROJECT_ROOT, text=True,
        ).strip(),
        "config": config,
        "generator_source": Path(__file__).read_text(),
        "versions": {k: importlib.metadata.version(k) for k in ("robosuite", "mujoco", "numpy")},
        "checks": "all states finite, unique, initially unsuccessful; all XML/state restorations checked",
        "cube_xyz_min": samples["cube_positions"].min(axis=0).tolist(),
        "cube_xyz_max": samples["cube_positions"].max(axis=0).tolist(),
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output, "x") as f:
        f.attrs["model_xml"] = xml
        f.attrs["env_args"] = json.dumps(metadata)
        f.attrs["purpose"] = "development; not heldout; fixed geometry, native reset sampling"
        f.attrs["generation_seed"] = spec["seed"]
        for name, values in samples.items():
            f.create_dataset(name, data=values)

    info["sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    with output.with_suffix(".json").open("x", encoding="utf-8") as stream:
        json.dump(info, stream, indent=2)
    print(json.dumps({k: info[k] for k in ("path", "sha256", "count", "seed", "checks")}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--reuse-existing", action="store_true",
        help="已有数据和清单通过评测校验后直接复用，二者均不存在则生成",
    )
    args = parser.parse_args()
    config = load_config(paths.PROJECT_ROOT / args.config)
    spec = config["random_set"]
    output = paths.PROJECT_ROOT / spec["path"]
    if output == output.with_suffix(".json"):
        parser.error("随机初态文件不能与同名 JSON 清单共用路径")
    if reuse_existing(output, config, reuse=args.reuse_existing):
        return

    with h5py.File(paths.PROJECT_ROOT / SOURCE, "r") as f:
        metadata = json.loads(f["data"].attrs["env_args"])
    env = make_environment(metadata, spec["seed"])
    try:
        env.reset()
        xml = env.sim.model.get_xml()
        samples = sample_states(env, spec["seed"], spec["count"])
        verify_restoration(env, xml, samples)
    finally:
        env.close()
    save_states(output, config, metadata, xml, samples)


if __name__ == "__main__":
    main()
