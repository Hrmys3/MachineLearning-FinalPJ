"""固定train20/train50与valid20的Push-T ACT训练入口。"""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import time

from mlpj.pusht.decoder import add_decoder_argument, configure_decoder, decoder_source, pinned_revision

ROOT = Path(__file__).resolve().parents[3]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def prepare_data(split, budget, base, action_representation="absolute"):
    from mlpj.pusht.act_data import compute_norm_stats, load_joint_episodes
    from mlpj.pusht.act_dataset import PushTACTDataset, FixedPushTACTDataset

    train_ids, valid_ids = list(split[budget]), list(split["valid20"])
    heldout_ids = set(split["heldout20"])
    if len(train_ids) != int(budget[5:]) or len(valid_ids) != 20:
        raise ValueError("fixed split size changed")
    if set(train_ids) & (set(valid_ids) | heldout_ids) or set(valid_ids) & heldout_ids:
        raise ValueError("train/valid/heldout overlap")
    episodes = load_joint_episodes(base, train_ids + valid_ids)
    dataset_class = PushTACTDataset
    stats = compute_norm_stats(episodes, train_ids)
    if action_representation == "residual":
        from mlpj.pusht.residual_data import ResidualDataset, residual_stats
        dataset_class = ResidualDataset
        stats = residual_stats(episodes, train_ids, horizon=50)
    elif action_representation != "absolute":
        raise ValueError(action_representation)
    train = dataset_class(base, episodes, train_ids, stats, horizon=50)
    valid = dataset_class(base, episodes, valid_ids, stats, horizon=50)
    positions = [(i, t) for i in valid_ids for t in
                 sorted({0, len(episodes[i][0]) // 2, len(episodes[i][0]) - 1})]
    return train, FixedPushTACTDataset(valid, positions), stats, train_ids, valid_ids, positions


def main(args):
    if not 0 <= args.early_probability <= 1 or args.early_frames < 1:
        raise ValueError("invalid early sampling mixture")
    os.chdir(ROOT)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    os.environ["ACT_ACTION_DIM"] = "14"
    upstream = ROOT / "third_party/pusht/RoboDojo/XPolicyLab"
    sys.path[:0] = [str(upstream / "policy/ACT"), str(upstream), str(ROOT / "src")]

    import numpy as np
    import torch
    import yaml
    from detr.act_policy import ACTPolicy
    from detr.main import get_args_parser
    from mlpj.pusht.act_data import ACT_CAMERA_NAMES
    from mlpj.pusht.act_sampling import sample_training_batch
    from mlpj.pusht.act_checkpoint import save_training_state, restore_training_state
    from mlpj.pusht.act_training import valid_act_losses
    from mlpj.pusht.plot_training import plot_metrics

    result = {"ok": False, "scope": "formal fixed-split ACT training", "budget": args.budget}
    started = time.perf_counter()
    try:
        revision = pinned_revision(upstream)
        source = decoder_source(upstream)
        # Acquire the checked idle GPU immediately; do not leave a long checksum race window.
        if not args.prepare_only:
            if not args.gpu_uuid:
                raise ValueError("training requires --gpu-uuid")
            os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid
            if torch.cuda.is_initialized():
                raise RuntimeError("CUDA initialized before idle check")
            before = subprocess.check_output(["nvidia-smi", "-i", args.gpu_uuid,
                "--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True)
            (out / "gpu-before.txt").write_text(before)
            index, uuid, used, util = [v.strip() for v in before.strip().split(",")]
            if (uuid != args.gpu_uuid or int(used) > args.max_existing_gpu_mib
                    or int(util) > args.max_existing_gpu_utilization):
                raise RuntimeError("selected GPU exceeds explicitly permitted existing usage")
            torch.cuda.set_device(0)
            torch.cuda.init()
        split_path = ROOT / "configs/pusht/splits_v1.json"
        split = json.loads(split_path.read_text())
        if (split["dataset"] != "RoboDojo-Benchmark/RoboDojo" or
                split["revision"] != "1127bda94f172d757386945af3eb3a6754d1a4e6" or
                split["task"] != "push_T" or split["embodiment"] != "arx_x5"):
            raise ValueError("fixed source identity changed")
        base = ROOT / "data/pusht/robodojo_demos/1127bda94f17/data/RoboDojo/push_T/arx_x5/data"
        train, valid, stats, train_ids, valid_ids, positions = prepare_data(split, args.budget, base, args.action_representation)
        source_dir = out / "sources"
        source_dir.mkdir()
        for path in [Path(__file__), split_path, *(ROOT / "src/mlpj/pusht" / name for name in
                      ("decoder.py", "act_data.py", "act_dataset.py", "act_training.py", "plot_training.py", "residual_data.py", "act_sampling.py", "act_checkpoint.py"))]:
            shutil.copy2(path, source_dir / path.name)
        data_hashes = {str(i): digest(base / f"episode_{i:07d}.hdf5") for i in train_ids + valid_ids}
        with (out / "dataset_stats.pkl").open("wb") as file:
            pickle.dump(stats, file)

        cfg = get_args_parser().parse_args(["--ckpt_dir", str(out), "--policy_class", "ACT",
                                            "--bench_name", "RoboDojo", "--task_name", "push_T",
                                            "--seed", str(args.seed), "--num_epochs", "1"])
        overrides = dict(lr=1e-5, lr_backbone=1e-5, kl_weight=10, chunk_size=50,
                         hidden_dim=512, dim_feedforward=3200, backbone="resnet18",
                         enc_layers=4, dec_layers=7, nheads=8, batch_size=args.batch_size,
                         camera_names=list(ACT_CAMERA_NAMES))
        for key, value in overrides.items():
            setattr(cfg, key, value)
        diff = subprocess.check_output(["git", "diff", "HEAD"], cwd=upstream)
        parameters = {"action_representation": args.action_representation, "budget": args.budget, "seed": args.seed, "updates": args.updates,
                      "val_every": args.val_every, "batch_size": args.batch_size,
                      "validation_batch_size": args.validation_batch_size or args.batch_size,
                      "sampling_block_size": args.sampling_block_size or args.batch_size,
                      "log_every": args.log_every,
                      "milestone_updates": args.milestone_updates,
                      "stop_after_update": args.stop_after_update,
                      "resume_from": str(args.resume_from) if args.resume_from else None,
                      "max_existing_gpu_mib": args.max_existing_gpu_mib,
                      "max_existing_gpu_utilization": args.max_existing_gpu_utilization,
                      "early_probability": args.early_probability, "early_frames": args.early_frames,
                      "train_episode_ids": train_ids, "stats_episode_ids": train_ids,
                      "valid_episode_ids": valid_ids, "heldout_episode_ids": split["heldout20"],
                      "fixed_validation_positions": positions, "model_selection": "valid20_masked_l1",
                      "model": vars(cfg), "split_sha256": digest(split_path), "data_sha256": data_hashes,
                      "source_sha256": {p.name: digest(p) for p in source_dir.iterdir()},
                      "head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                      "decoder_output_layer": args.decoder_output_layer,
                      "decoder_source": source,
                      "xpolicylab_head": revision,
                      "xpolicylab_diff_sha256": hashlib.sha256(diff).hexdigest(),
                      "torch": str(torch.__version__), "numpy": str(np.__version__)}
        (out / "parameters.yaml").write_text(yaml.safe_dump(parameters, allow_unicode=True, sort_keys=False))
        (source_dir / "xpolicylab.diff").write_bytes(diff)

        if args.prepare_only:
            result.update(ok=True, prepared=True, train_count=len(train_ids), valid_count=len(valid_ids),
                          train_frames=sum(len(train.episodes[i][0]) for i in train_ids))
            return 0
        print(f"[start] budget={args.budget} decoder_output_layer={args.decoder_output_layer} train_episodes={len(train_ids)} "
              f"train_frames={sum(len(train.episodes[i][0]) for i in train_ids)} "
              f"valid_episodes={len(valid_ids)} valid_positions={len(valid)} "
              f"updates={args.updates} batch={args.batch_size} seed={args.seed} "
              f"val_every={args.val_every} log_every={args.log_every} "
              f"gpu={uuid} output={out}", flush=True)
        torch.set_num_threads(4)
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.cuda.set_device(0)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        policy = ACTPolicy(overrides, model_cfg=cfg).cuda()
        configure_decoder(policy.model, args.decoder_output_layer)
        optimizer = policy.configure_optimizers()
        rng = np.random.default_rng(args.seed)

        def loss_for(batch):
            images, qpos, actions, mask = [torch.stack([x[j] for x in batch]).cuda() for j in range(4)]
            losses = valid_act_losses(policy(qpos, images, actions, mask), mask, kl_weight=10)
            if not all(torch.isfinite(v).all() for v in losses.values()):
                raise RuntimeError("non-finite ACT loss")
            return losses

        def evaluate():
            policy.eval()
            l1_weighted = 0.0
            valid_actions = 0
            kl_sum = 0.0
            with torch.random.fork_rng(devices=[0]):
                torch.manual_seed(args.seed + 1000)
                with torch.no_grad():
                    for start in range(0, len(valid), parameters["validation_batch_size"]):
                        batch = [valid[i] for i in range(start, min(start + parameters["validation_batch_size"], len(valid)))]
                        losses = loss_for(batch)
                        count = sum(int((~sample[3]).sum()) for sample in batch)
                        l1_weighted += float(losses["l1"].item()) * count
                        valid_actions += count
                        kl_sum += float(losses["kl"].item()) * len(batch)
            l1 = l1_weighted / valid_actions
            kl = kl_sum / len(valid)
            return {"l1": l1, "kl": kl, "loss": l1 + 10 * kl}

        best_l1 = float("inf")
        best_update = None
        start_update = 0
        stop_update = args.stop_after_update or args.updates
        if args.resume_from:
            previous = args.resume_from.resolve()
            prior_parameters = yaml.safe_load((previous / "parameters.yaml").read_text())
            for key in ("decoder_output_layer", "decoder_source", "budget", "seed", "updates", "val_every", "batch_size", "action_representation",
                        "early_probability", "early_frames", "split_sha256", "data_sha256", "source_sha256",
                        "milestone_updates", "validation_batch_size", "sampling_block_size", "xpolicylab_head", "xpolicylab_diff_sha256", "torch", "numpy"):
                if prior_parameters.get(key) != parameters[key]:
                    raise ValueError(f"resume configuration/source mismatch: {key}")
            for key, value in parameters["model"].items():
                if key != "ckpt_dir" and prior_parameters["model"][key] != value:
                    raise ValueError(f"resume model mismatch: {key}")
            if not (previous / "policy_best.ckpt").is_file():
                raise ValueError("resume requires preserved best checkpoint")
            start_update, best_l1, best_update = restore_training_state(
                previous / "training_state.pt", policy, optimizer, rng)
            if not 0 <= start_update < stop_update:
                raise ValueError("resume update must precede requested stop")
            shutil.copy2(previous / "policy_best.ckpt", out / "policy_best.ckpt")
            parameters["resume_state_sha256"] = digest(previous / "training_state.pt")
            parameters["resume_update"] = start_update
            (out / "parameters.yaml").write_text(yaml.safe_dump(parameters, allow_unicode=True, sort_keys=False))
            print(f"[resume] update={start_update} stop={stop_update} best={best_l1}@{best_update}", flush=True)
        train_started = time.perf_counter()
        recent = {key: 0.0 for key in ("l1", "kl", "loss", "grad_norm")}
        recent_count = 0
        for update in range(start_update, stop_update + 1):
            if update == start_update or update % args.val_every == 0 or update == stop_update:
                metrics = evaluate()
                with (out / "metrics.jsonl").open("a") as file:
                    file.write(json.dumps({"kind": "valid20", "update": update, **metrics}) + "\n")
                improved = metrics["l1"] < best_l1
                if improved:
                    best_l1, best_update = metrics["l1"], update
                    torch.save(policy.state_dict(), out / "policy_best.ckpt")
                plot_metrics(out / "metrics.jsonl", out / "training_curves.png", best_update)
                elapsed = time.perf_counter() - train_started
                eta = elapsed / (update - start_update) * (stop_update - update) if update > start_update else None
                eta_text = f" eta~={eta:.1f}s" if eta is not None else ""
                print(f"[valid20] update={update}/{args.updates} "
                      f"l1={metrics['l1']:.6f} kl={metrics['kl']:.6f} loss={metrics['loss']:.6f} "
                      f"best_l1={best_l1:.6f}@{best_update} saved_best={improved} "
                      f"elapsed={elapsed:.1f}s{eta_text}", flush=True)
            if update in args.milestone_updates or (update == stop_update and args.stop_after_update):
                torch.save(policy.state_dict(), out / f"policy_update_{update}.ckpt")
                shutil.copy2(out / "policy_best.ckpt", out / f"policy_best_at_{update}.ckpt")
                save_training_state(out / "training_state.pt", policy, optimizer, rng,
                                    update, best_l1, best_update)
                print(f"[milestone] update={update} exposures={update * args.batch_size}", flush=True)
            if update == stop_update:
                break
            policy.train()
            samples = sample_training_batch(rng, train_ids, train.episodes, args.batch_size,
                                            args.early_probability, args.early_frames,
                                            parameters["sampling_block_size"])
            ids = [i for i, t in samples]
            batch = [train.get_at(i, t) for i, t in samples]
            optimizer.zero_grad(set_to_none=True)
            losses = loss_for(batch)
            losses["loss"].backward()
            grad = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            with (out / "metrics.jsonl").open("a") as file:
                file.write(json.dumps({"kind": "train", "update": update + 1,
                    "episode_ids": [int(i) for i in ids], "positions": samples, "l1": float(losses["l1"].item()),
                    "kl": float(losses["kl"].item()), "loss": float(losses["loss"].item()),
                    "grad_norm": float(grad.item())}) + "\n")
            for key, value in (("l1", losses["l1"]), ("kl", losses["kl"]),
                               ("loss", losses["loss"]), ("grad_norm", grad)):
                recent[key] += float(value.item())
            recent_count += 1
            if (update + 1) % args.log_every == 0 or update + 1 == stop_update:
                elapsed = time.perf_counter() - train_started
                eta = elapsed / (update + 1 - start_update) * (stop_update - update - 1)
                print(f"[train] update={update + 1}/{args.updates} window={recent_count} "
                      f"l1={recent['l1']/recent_count:.6f} "
                      f"kl={recent['kl']/recent_count:.6f} "
                      f"loss={recent['loss']/recent_count:.6f} "
                      f"grad_norm={recent['grad_norm']/recent_count:.3f} "
                      f"elapsed={elapsed:.1f}s eta~={eta:.1f}s", flush=True)
                recent = {key: 0.0 for key in recent}
                recent_count = 0
        torch.save(policy.state_dict(), out / "policy_last.ckpt")
        del optimizer, policy
        gc.collect()
        torch.cuda.empty_cache()
        restored = ACTPolicy(overrides, model_cfg=cfg)
        configure_decoder(restored.model, args.decoder_output_layer)
        restored.load_state_dict(torch.load(out / "policy_last.ckpt", map_location="cpu", weights_only=True))
        restored.cuda().eval()
        sample = train.get_at(train_ids[0], 0)
        with torch.no_grad():
            pred = restored(sample[1][None].cuda(), sample[0][None].cuda())
        if pred.shape != (1, 50, 14) or not torch.isfinite(pred).all():
            raise RuntimeError("checkpoint reload inference invalid")
        result.update(ok=True, updates=stop_update, planned_updates=args.updates,
                      training_complete=stop_update == args.updates, resumed_from_update=start_update, best_update=best_update, best_valid_l1=best_l1,
                      decoder_output_layer=args.decoder_output_layer,
                      parameters_sha256=digest(out / "parameters.yaml"),
                      stats_sha256=digest(out / "dataset_stats.pkl"),
                      best_checkpoint_sha256=digest(out / "policy_best.ckpt"),
                      checkpoint_sha256=digest(out / "policy_last.ckpt"),
                      prediction_shape=list(pred.shape), physical_index=int(index),
                      peak_allocated_mib=torch.cuda.max_memory_allocated() / 1024**2,
                      peak_reserved_mib=torch.cuda.max_memory_reserved() / 1024**2)
        plot_metrics(out / "metrics.jsonl", out / "training_curves.png", best_update)
        return 0
    except BaseException as exc:
        result["error"] = repr(exc)
        raise
    finally:
        result["elapsed_seconds"] = time.perf_counter() - started
        (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", choices=("train20", "train50"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    add_decoder_argument(parser, training=True)
    parser.add_argument("--gpu-uuid")
    parser.add_argument("--max-existing-gpu-mib", type=int, default=9,
                        help="existing GPU memory ceiling; increase only with explicit sharing authorization")
    parser.add_argument("--max-existing-gpu-utilization", type=int, default=0)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--val-every", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--sampling-block-size", type=int, help="fixed sampling RNG grouping for equal-exposure batch comparisons")
    parser.add_argument("--validation-batch-size", type=int, help="fixed validation batch size; defaults to training batch size")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--action-representation", choices=("absolute", "residual"), default="absolute")
    parser.add_argument("--early-probability", type=float, default=0.0)
    parser.add_argument("--early-frames", type=int, default=10)
    parser.add_argument("--milestone-updates", type=int, nargs="*", default=[])
    parser.add_argument("--stop-after-update", type=int,
                        help="planned stage boundary; saves resumable state without changing total budget")
    parser.add_argument("--resume-from", type=Path,
                        help="trusted previous stage directory; requires identical data, source and training configuration")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.max_existing_gpu_mib < 0 or not 0 <= args.max_existing_gpu_utilization <= 100:
        parser.error("invalid existing GPU usage limits")
    if min(args.updates, args.val_every, args.batch_size, args.log_every) < 1:
        parser.error("updates, val-every, batch-size and log-every must be positive")
    if args.sampling_block_size is not None and (args.sampling_block_size < 1 or args.batch_size % args.sampling_block_size):
        parser.error("batch-size must be a multiple of sampling-block-size")
    if args.validation_batch_size is not None and args.validation_batch_size < 1:
        parser.error("validation-batch-size must be positive")
    if args.stop_after_update is not None and not 1 <= args.stop_after_update <= args.updates:
        parser.error("stop-after-update must be within total updates")
    if any(i < 1 or i > args.updates for i in args.milestone_updates):
        parser.error("milestone updates must be within total updates")
    raise SystemExit(main(args))
