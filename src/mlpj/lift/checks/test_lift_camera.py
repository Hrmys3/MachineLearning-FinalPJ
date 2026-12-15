"""检查 Lift 相机帧与图像方向。"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from mlpj.common.paths import PROJECT_ROOT


def main():
    parser = argparse.ArgumentParser(description="检查 Lift 渲染和图像方向，已有图片不覆盖")
    parser.add_argument("--output", type=Path, default=Path("outputs/lift"))
    output = PROJECT_ROOT / parser.parse_args().output
    raw = output / "lift_camera_raw.png"
    flipped = output / "lift_camera_flipped.png"
    if raw.exists() or flipped.exists():
        parser.error("相机检查图已存在，请用 --output 指定其他目录")

    import robosuite as suite
    from robosuite.controllers import load_composite_controller_config

    env = None

    try:
        controller = load_composite_controller_config(
            controller="BASIC",
            robot="Panda",
        )

        env = suite.make(
            env_name="Lift",
            robots="Panda",
            controller_configs=controller,
            has_renderer=False,
            has_offscreen_renderer=True,
            use_camera_obs=True,
            camera_names="agentview",
            camera_heights=128,
            camera_widths=128,
            control_freq=20,
            horizon=100,
        )

        obs = env.reset()
        low, _ = env.action_spec

        for _ in range(10):
            obs, _, _, _ = env.step(np.zeros_like(low))

        frame = obs["agentview_image"]
        print("Image shape:", frame.shape)
        print("Image dtype:", frame.dtype)
        print("Pixel range:", frame.min(), frame.max())
        print("Pixel standard deviation:", float(frame.std()))

        output.mkdir(parents=True, exist_ok=True)

        # 同时保存原图与上下翻转版本，方便核对相机图像方向。
        with raw.open("xb") as file:
            Image.fromarray(frame).save(file, format="PNG")
        with flipped.open("xb") as file:
            Image.fromarray(np.flipud(frame)).save(file, format="PNG")

        print("PASS: camera frames saved to", output.resolve())

    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
