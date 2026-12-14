"""Audit ACT latent use on fixed training demonstrations without simulation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys

from mlpj.pusht.decoder import add_decoder_argument, audit_layer, configure_decoder

ROOT = Path(__file__).resolve().parents[3]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid
    os.environ["ACT_ACTION_DIM"] = "14"
    upstream = ROOT / "third_party/pusht/RoboDojo/XPolicyLab"
    sys.path[:0] = [str(ROOT / "src"), str(upstream / "policy/ACT"), str(upstream)]
    import yaml

    run = args.run_dir.resolve()
    frozen = yaml.safe_load((run / "parameters.yaml").read_text())
    decoder_output_layer = audit_layer(run, frozen, args.decoder_output_layer)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    gpu = subprocess.check_output(["nvidia-smi", "-i", args.gpu_uuid,
        "--query-gpu=uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True).strip()
    (out / "gpu-before.txt").write_text(gpu + "\n")
    uuid, used, util = [part.strip() for part in gpu.split(",")]
    if uuid != args.gpu_uuid or int(used) >= 10 or int(util) != 0:
        raise RuntimeError(f"GPU is not idle: {gpu}")
    import numpy as np
    import torch
    from torchvision.transforms import Normalize
    from detr.act_policy import ACTPolicy
    from mlpj.pusht.act_data import load_joint_episodes
    from mlpj.pusht.act_dataset import PushTACTDataset

    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    ids = tuple(args.episodes)
    if any(i not in frozen["train_episode_ids"] for i in ids):
        raise ValueError("audit episodes must belong to this checkpoint's training split")
    base = ROOT / "data/pusht/robodojo_demos/1127bda94f17/data/RoboDojo/push_T/arx_x5/data"
    episodes = load_joint_episodes(base, ids)
    with (run / "dataset_stats.pkl").open("rb") as f:
        stats = pickle.load(f)
    dataset = PushTACTDataset(base, episodes, ids, stats, horizon=50)
    cfg = dict(frozen["model"])
    cfg["device"] = "cuda:0"
    policy = ACTPolicy(cfg, model_cfg=type("Config", (), cfg)()).cuda().eval()
    checkpoint = run / "policy_best.ckpt"
    policy.load_state_dict(torch.load(checkpoint, map_location="cuda:0", weights_only=True))
    network = policy.model
    configure_decoder(network, decoder_output_layer)
    normalize = Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    record = {"seed": args.seed, "episodes": list(ids), "timestep": 0, "chunk_size": 50,
              "decoder_output_layer": decoder_output_layer,
              "decoder_sha256": sha(ROOT / "src/mlpj/pusht/decoder.py"),
              "gpu_uuid": uuid, "checkpoint_sha256": sha(checkpoint),
              "parameters_sha256": sha(run / "parameters.yaml"),
              "stats_sha256": sha(run / "dataset_stats.pkl"),
              "script_sha256": sha(__file__), "data_sha256": {}, "samples": {}}

    def metrics(pred, target):
        difference = pred - target
        velocity_difference = np.diff(pred, axis=0) - np.diff(target, axis=0)
        spans = np.ptp(pred, axis=0)
        target_spans = np.ptp(target, axis=0)
        return {"raw_l1_by_dim": np.mean(np.abs(difference), axis=0).tolist(),
                "temporal_error_by_dim": np.mean(np.abs(velocity_difference), axis=0).tolist(),
                "range_ratio_by_dim": (spans / np.maximum(target_spans, 1e-6)).tolist(),
                "raw_l1": float(np.mean(np.abs(difference))),
                "temporal_error": float(np.mean(np.abs(velocity_difference))),
                "left_range_l2": float(np.linalg.norm(spans[:6])),
                "right_range_l2": float(np.linalg.norm(spans[7:13])),
                "min_by_dim": pred.min(axis=0).tolist(), "max_by_dim": pred.max(axis=0).tolist(),
                "std_by_dim": pred.std(axis=0).tolist()}

    for episode_id in ids:
        path = base / f"episode_{episode_id:07d}.hdf5"
        record["data_sha256"][str(episode_id)] = sha(path)
        image, qpos, action, mask = dataset.get_at(episode_id, 0)
        image_np = image.numpy()
        qpos_np = qpos.numpy()
        action_np = action.numpy()
        mask_np = mask.numpy()
        image = image[None].cuda()
        qpos = qpos[None].cuda()
        action = action[None].cuda()
        mask = mask[None].cuda()
        latent = {}
        override = {"value": None}

        def capture(_module, _inputs, output):
            latent["mu"] = output[:, :network.latent_dim].detach().clone()
            latent["logvar"] = output[:, network.latent_dim:].detach().clone()

        def substitute(_module, inputs):
            latent["z_used"] = (override["value"] if override["value"] is not None else inputs[0]).detach().clone()
            if override["value"] is not None:
                return (override["value"],)

        hook_mu = network.latent_proj.register_forward_hook(capture)
        hook_z = network.latent_out_proj.register_forward_pre_hook(substitute)
        results = {}
        samples = {}
        try:
            with torch.no_grad():
                torch.manual_seed(args.seed)
                for mode in ("posterior_sample", "prior_mean", "posterior_mean", "prior_sample"):
                    if mode == "posterior_mean":
                        override["value"] = latent["mu"] if "mu" in latent else None
                    elif mode == "prior_sample":
                        override["value"] = torch.randn((1, network.latent_dim), device="cuda:0")
                    else:
                        override["value"] = None
                    if mode.startswith("posterior"):
                        pred, _, _ = network(qpos, normalize(image), None, action, mask)
                    else:
                        pred, _, _ = network(qpos, normalize(image), None)
                    results[mode] = pred[0].cpu().numpy() * stats["action_std"] + stats["action_mean"]
                    samples[mode] = latent["z_used"].cpu().numpy()
        finally:
            hook_mu.remove()
            hook_z.remove()
        target = action_np * stats["action_std"] + stats["action_mean"]
        mu = latent["mu"].cpu().numpy()[0]
        logvar = latent["logvar"].cpu().numpy()[0]
        kl = float(0.5 * np.sum(np.exp(logvar) + mu**2 - 1 - logvar))
        np.savez_compressed(out / f"episode_{episode_id:07d}.npz", target=target,
                            **results, mu=mu, logvar=logvar, qpos=qpos_np,
                            image=image_np, is_pad=mask_np,
                            **{f"{name}_z": value for name, value in samples.items()})
        record["samples"][str(episode_id)] = {
            "image_sha256": hashlib.sha256(image_np.tobytes()).hexdigest(),
            "qpos_sha256": hashlib.sha256(qpos_np.tobytes()).hexdigest(),
            "target_sha256": hashlib.sha256(target.tobytes()).hexdigest(),
            "valid_actions": int((~mask_np).sum()),
            "mu_l2": float(np.linalg.norm(mu)), "mu": mu.tolist(),
            "logvar_mean": float(logvar.mean()), "logvar": logvar.tolist(),
            "kl": kl, "z_l2": {name: float(np.linalg.norm(value)) for name, value in samples.items()},
            "modes": {name: metrics(value, target) for name, value in results.items()},
            "posterior_prior_max_abs": float(np.max(np.abs(results["posterior_mean"]-results["prior_mean"]))) }
    (out / "result.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"output": str(out), "summary": {k: {"kl": v["kl"],
        "mu_l2": v["mu_l2"], "gap": v["posterior_prior_max_abs"],
        "l1": {m: x["raw_l1"] for m, x in v["modes"].items()}}
        for k, v in record["samples"].items()}}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    add_decoder_argument(parser)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, nargs="+", default=[79, 93])
    parser.add_argument("--seed", type=int, default=0)
    main(parser.parse_args())
