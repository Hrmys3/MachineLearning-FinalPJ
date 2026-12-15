"""恢复官方示范初态，执行记录动作，检查环境与动作兼容性。"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from mlpj.common import paths

SOURCE = Path("data/lift/robomimic_source/v1.5/lift/ph/demo_v15.hdf5")
# 官方 HDF5 中的示范名，与随机开发初态的行号无关。
DEMOS = ("demo_0", "demo_1", "demo_2")


def decode(value: str | bytes) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else value


def make_environment(metadata: dict):
    """沿用官方控制参数，关闭相机与渲染。"""
    import robosuite as suite

    kwargs = metadata["env_kwargs"].copy()
    kwargs.update(
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        lite_physics=False,
    )
    return suite.make(metadata["env_name"], **kwargs)


def restore_demo(env, xml: str, initial_state: np.ndarray) -> None:
    """切换到该示范的模型，再同步机器人控制器目标与观测缓存。"""
    env.reset()
    env.reset_from_xml_string(env.edit_model_xml(xml))
    env.sim.reset()
    env.sim.set_state_from_flattened(initial_state)
    env.sim.forward()

    env.robots[0].reset(deterministic=True)
    env.sim.set_state_from_flattened(initial_state)
    env.sim.forward()
    env._update_observables(force=True)


def replay_demo(env, name: str, demo: h5py.Group) -> dict:
    states = demo["states"][:]
    actions = demo["actions"][:]
    if not len(states) or len(states) < len(actions):
        raise ValueError(f"{name} 缺少初态或动作对应的状态帧")
    restore_demo(env, decode(demo.attrs["model_file"]), states[0])

    # 扁平状态的第一项是仿真时间，其后是 nq 个广义位置。
    qpos = slice(1, 1 + env.sim.model.nq)
    max_qpos_error = 0.0
    success_any = bool(env._check_success())
    for t, action in enumerate(actions):
        # 示范记录的是动作执行前的状态，不能与执行后的观测比较。
        current = env.sim.get_state().flatten()
        error = np.max(np.abs(current[qpos] - states[t, qpos]))
        max_qpos_error = max(max_qpos_error, float(error))
        env.step(action)
        success_any = success_any or bool(env._check_success())

    return {
        "demo": name,
        "steps": len(actions),
        "success_any": success_any,
        "success_final": bool(env._check_success()),
        "max_qpos_error": max_qpos_error,
    }


def replay_source(source: Path) -> list[dict]:
    results = []
    with h5py.File(source, "r") as f:
        data = f["data"]
        metadata = json.loads(decode(data.attrs["env_args"]))
        env = make_environment(metadata)
        try:
            for name in DEMOS:
                result = replay_demo(env, name, data[name])
                results.append(result)
                print(json.dumps(result, indent=2), flush=True)
        finally:
            env.close()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/lift/source_replay_results.json"),
        help="新的 JSON 结果文件",
    )
    output = paths.PROJECT_ROOT / parser.parse_args().output
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"{output} 已存在，请用 --output 选择新文件")

    results = replay_source(paths.PROJECT_ROOT / SOURCE)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2)
    print("Saved:", output.resolve())


if __name__ == "__main__":
    main()
