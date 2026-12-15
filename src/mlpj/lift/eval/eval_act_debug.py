"""单个验证初态的 ACT 闭环调试；不作为正式成功率结果。"""

from argparse import ArgumentParser
import json
from pathlib import Path

from PIL import Image

from mlpj.common import paths
from mlpj.common.performance import Timings
from mlpj.lift.config import DEFAULT_CONFIG, add_decoder_argument, load_config
from mlpj.lift.eval.eval_act_one import (
    BASE,
    CONTROL_FREQ,
    PolicyRuntime,
    demo_camera_flips,
    episode_environment,
    image_array,
    load_demo,
)

STEPS = 200
HORIZON = 5


def debug_rollout(runtime, env, obs, flips, settings, timings):
    """不启用保持规则，按原调试协议保存每步画面。"""
    frames = [Image.fromarray(image_array(obs, "agentview", flips))]
    first_success = None
    step = 0
    while step < STEPS:
        _, _, chunk = runtime.predict(obs, flips, settings, timings)
        for action in chunk[:min(HORIZON, STEPS - step)]:
            obs, _, _, _ = env.step(action)
            step += 1
            success = bool(env._check_success())
            if success and first_success is None:
                first_success = step
            frames.append(Image.fromarray(image_array(obs, "agentview", flips)))

        if step % CONTROL_FREQ == 0:
            print("step:", step, "success:", success, "cube_z:", float(obs["cube_pos"][2]), flush=True)
    return frames, first_success


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="读取评测权重路径")
    parser.add_argument("--checkpoint", type=Path, help="覆盖配置中的权重路径")
    add_decoder_argument(parser, evaluating=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/lift/act_debug"), help="新调试目录")
    args = parser.parse_args()
    output = paths.PROJECT_ROOT / args.output
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"{output} 已存在，请用 --output 选择新目录")

    args.settings = load_config(paths.PROJECT_ROOT / args.config)
    settings = args.settings["eval"]
    checkpoint = args.checkpoint or Path(settings["checkpoint"])
    args.checkpoint = paths.PROJECT_ROOT / checkpoint
    if args.decoder_output_layer is not None:
        settings["decoder_output_layer"] = args.decoder_output_layer
    # 调试入口沿用 FP32 和 no_grad，不继承批量测速的编译、线程或混合精度选项。
    settings.update(compile_model=False, inference_mode=False, precision="fp32")
    args.settings["performance"]["torch_threads"] = None
    runtime = PolicyRuntime(args)
    output.mkdir(parents=True, exist_ok=False)
    import robosuite as suite

    episode_id = json.loads((BASE / "splits.json").read_text())["valid"][0]
    timings = Timings(enabled=False)
    with episode_environment(suite, load_demo(episode_id), STEPS, timings) as (env, obs):
        flips = demo_camera_flips(obs, episode_id)
        frames, first_success = debug_rollout(runtime, env, obs, flips, settings, timings)
        result = {
            "checkpoint": str(checkpoint),
            "validation_episode": episode_id,
            "steps": STEPS,
            "success_any": first_success is not None,
            "success_final": bool(env._check_success()),
            "first_success_step": first_success,
            "image_flips": flips,
        }

    frames[0].save(
        output / "rollout.gif", save_all=True, append_images=frames[1:], duration=50, loop=0,
    )
    payload = json.dumps(result, indent=2)
    (output / "result.json").write_text(payload)
    print(payload)
    print("GIF:", (output / "rollout.gif").resolve())


if __name__ == "__main__":
    main()
