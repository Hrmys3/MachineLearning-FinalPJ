"""Run official Pi_05 inference on two training demonstrations after GPU preflight."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
ROBO = ROOT / "third_party/pusht/RoboDojo"
POLICY = ROBO / "XPolicyLab/policy/Pi_05"
KEYS = ("left_arm_joint_state", "left_ee_joint_state", "right_arm_joint_state", "right_ee_joint_state")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--demos", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    query = ["nvidia-smi", "-i", args.gpu_uuid]
    status = subprocess.check_output(query + ["--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True)
    processes = subprocess.check_output(query + ["--query-compute-apps=pid", "--format=csv,noheader"], text=True)
    memory, utilization = map(int, status.split(","))
    if memory > 64 or utilization or processes.strip():
        raise RuntimeError("GPU is occupied")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid
    sys.path[:0] = list(map(str, [POLICY, POLICY / "openpi/src", ROBO]))
    import cv2
    import h5py
    import jax
    import numpy as np
    import yaml
    from model import Model

    assert jax.default_backend() == "gpu"
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = yaml.safe_load((POLICY / "deploy.yml").read_text())
    cfg.update(task_name="push_T", env_cfg_type="arx_x5", model_path=str(args.checkpoint.resolve()))
    model = Model(cfg)
    results = []
    for episode, t in [(0, 12), (79, 0)]:
        with h5py.File(args.demos / f"episode_{episode:07d}.hdf5") as f:
            state = {k: f["state"][k+"s"][t] for k in KEYS}
            vision = {}
            for cam in ["cam_head", "cam_left_wrist", "cam_right_wrist"]:
                image = cv2.imdecode(np.frombuffer(f[f"vision/{cam}/colors"][t], np.uint8), cv2.IMREAD_COLOR)
                vision[cam] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            obs = dict(state=state, vision=vision, instruction=f["instruction"].asstr()[()])
            model.update_obs(obs)
            encoded = model.observation_window
            np.testing.assert_allclose(encoded["state"][0], np.concatenate(list(state.values())))
            for cam, image in vision.items():
                np.testing.assert_array_equal(encoded["images"]["cam_high" if cam=="cam_head" else cam][0], image.transpose(2,0,1))
            start = time.monotonic()
            actions = model.get_action()
            prediction = np.stack([np.concatenate([a[k] for k in KEYS]) for a in actions])
            assert prediction.ndim == 2 and prediction.shape[1] == 14 and np.isfinite(prediction).all()
            target = np.concatenate([f["action"][k+"s"][t:t+len(actions)] for k in KEYS], axis=1)
            np.save(args.output / f"prediction_{episode}.npy", prediction)
            results.append(dict(episode=episode,t=t,shape=prediction.shape,seconds=time.monotonic()-start,
                                raw_l1=float(np.abs(target-prediction).mean()),min=prediction.min(0).tolist(),max=prediction.max(0).tolist()))
    (args.output / "results.json").write_text(json.dumps(results, indent=2))
    print(results)


if __name__ == "__main__":
    main()
