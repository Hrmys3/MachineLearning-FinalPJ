"""用零动作检查 Panda Lift 物理仿真。"""

import argparse
import numpy as np


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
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
            has_offscreen_renderer=False,
            use_camera_obs=False,
            use_object_obs=True,
            control_freq=20,
            horizon=100,
        )

        obs = env.reset()
        low, high = env.action_spec

        print("Observation keys:", list(obs.keys()))
        print("Action dimension:", len(low))
        print("Action range:", low, high)
        print("Initial cube position:", obs["cube_pos"])

        action = np.zeros_like(low)

        for step in range(20):
            obs, reward, done, info = env.step(action)
            if step % 5 == 0:
                print(f"step={step:02d}, reward={reward:.3f}, done={done}, cube_pos={obs['cube_pos']}")

        print("PASS: Lift reset and 20 simulation steps completed.")

    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
