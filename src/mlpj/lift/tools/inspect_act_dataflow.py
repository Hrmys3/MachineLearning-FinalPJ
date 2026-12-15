"""ACT50/H2数据流采样：只读闭环重放及独立副本训练诊断，不改原权重。"""

import argparse
import copy
import hashlib
import json
import os
import random
import subprocess
import sys
from argparse import Namespace
from contextlib import chdir
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F

from mlpj.common.paths import PROJECT_ROOT
from mlpj.lift.config import load_config


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stats(tensor):
    if not torch.is_tensor(tensor):
        tensor = torch.as_tensor(tensor)
    x = tensor.detach().cpu()
    a = x.double().reshape(-1)
    finite = a[torch.isfinite(a)]
    return dict(
        shape=list(x.shape),
        dtype=str(x.dtype),
        numel=x.numel(),
        nonfinite=int(a.numel() - finite.numel()),
        min=float(finite.min()) if len(finite) else None,
        max=float(finite.max()) if len(finite) else None,
        mean=float(finite.mean()) if len(finite) else None,
        std=float(finite.std(unbiased=False)) if len(finite) else None,
        l2=float(torch.linalg.vector_norm(finite)) if len(finite) else None,
        first_values=[float(v) if torch.isfinite(v) else None for v in a[:8]],
    )


def tensors(value, prefix=""):
    if torch.is_tensor(value):
        yield prefix, value
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            yield from tensors(v, f"{prefix}/{i}")
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from tensors(v, f"{prefix}/{k}")


class TensorTrace:
    def __init__(self, model, root):
        self.root = root
        self.context = None
        self.handles = []
        self.calls = {}
        self.file = (root / "activations.jsonl").open("x")
        for name, module in model.named_modules():
            self.handles.append(module.register_forward_hook(self.hook(name or "MODEL"), with_kwargs=True))

    def begin(self, label):
        self.context = label
        self.calls = {}

    def record(self, name, value, full=False):
        for key, tensor in tensors(value):
            record = {"context": self.context, "name": name + key, **stats(tensor)}
            self.file.write(json.dumps(record, allow_nan=False) + "\n")
            if full:
                folder = self.root / "tensors" / self.context
                folder.mkdir(parents=True, exist_ok=True)
                np.save(
                    folder / (name.replace("/", "_") + key.replace("/", "_") + ".npy"),
                    tensor.detach().cpu().numpy(),
                )

    def hook(self, name):
        def hook(module, args, kwargs, output):
            if self.context is None:
                return
            count = self.calls.get(name, 0)
            self.calls[name] = count + 1
            label = f"{name}#{count}"
            self.record(label + ".input", args, full=name == "MODEL")
            self.record(label + ".kwargs", kwargs)
            self.record(
                label + ".output",
                output,
                full=name in {"MODEL", "latent_proj", "latent_out_proj", "action_head", "is_pad_head"},
            )
            if isinstance(module, torch.nn.MultiheadAttention):
                self.attention(module, args, kwargs, label)

        return hook

    @torch.no_grad()
    def attention(self, module, args, kwargs, label):
        q = args[0] if args else kwargs["query"]
        k = args[1] if len(args) > 1 else kwargs["key"]
        v = args[2] if len(args) > 2 else kwargs["value"]
        weight = module.in_proj_weight.detach()
        bias = module.in_proj_bias.detach()
        q, k, v = [F.linear(x.detach(), w, b) for x, w, b in zip([q, k, v], weight.chunk(3), bias.chunk(3))]

        def heads(x):
            length, batch, dim = x.shape
            return x.reshape(length, batch, module.num_heads, dim // module.num_heads).permute(1, 2, 0, 3)

        q, k, v = map(heads, [q, k, v])
        logits = (q @ k.transpose(-1, -2)) / (module.head_dim**0.5)
        mask = kwargs.get("key_padding_mask")
        if mask is not None:
            logits = logits.masked_fill(mask[:, None, None, :], float("-inf"))
        probabilities = logits.softmax(-1)
        # Extra detached algebra only; no dropout/RNG and never replaces native output.
        self.record(label + ".Q", q)
        self.record(label + ".K", k)
        self.record(label + ".V", v)
        # Masked logits contain intentional -inf; store finite statistics plus count.
        safe = logits.detach().cpu()
        finite = safe[torch.isfinite(safe)]
        self.record(label + ".finite_masked_logits", finite)
        self.record(label + ".softmax_before_dropout", probabilities, full=True)
        self.record(label + ".head_context_before_dropout", probabilities @ v)
        self.record(label + ".entropy", -(probabilities * probabilities.clamp_min(1e-30).log()).sum(-1))
        self.file.flush()

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.file.close()


def finalize_artifacts(output):
    """保存采集源码与结构审计证据，最后生成产物哈希清单。"""
    rows = [json.loads(line) for line in (output / "activations.jsonl").read_text().splitlines()]
    selection = {}
    for context in sorted({row["context"] for row in rows}):
        by_name = {row["name"]: row for row in rows if row["context"] == context}
        head = by_name["action_head#0.input/0"]
        first = by_name["transformer.decoder.norm#0.output"]
        matched = all(head[key] == first[key] for key in ["min", "max", "mean", "std", "l2", "first_values"])
        if not matched:
            raise ValueError("动作头与第0层解码输出不匹配")
        selection[context] = {"action_head_matches_first_decoder_normalized_output": True}
    inventory = json.loads((output / "model_inventory.json").read_text())
    training = json.loads((output / "training/summary.json").read_text())
    zero = all(
        value is not None and value["l2"] == 0
        for name, value in training["gradients_before"].items()
        if any(name.startswith(f"transformer.decoder.layers.{i}.") for i in [1, 2, 3])
    )
    (output / "audit_checks.json").write_text(
        json.dumps(
            dict(
                first_decoder_selection=selection,
                layer1_2_3_task_gradients_zero=zero,
                parameter_inventory_verified=sum(p["numel"] for p in inventory["parameters"].values())
                == 21870600,
            ),
            indent=2,
        )
    )
    sources = [
        Path("src/mlpj/lift/train/train_act_lift.py"),
        Path("src/mlpj/lift/data/cache_lift_data.py"),
        Path("src/mlpj/lift/data/prepare_lift_splits.py"),
        *Path("third_party/lift/act_lift/detr/models").glob("*.py"),
    ]
    for source in sources:
        target = output / "sources" / source
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
    manifest = {
        str(path.relative_to(output)): digest(path)
        for path in sorted(output.rglob("*"))
        if path.is_file() and path.name != "artifact_manifest.json"
    }
    (output / "artifact_manifest.json").write_text(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=Path("outputs/lift/act_lift50_s42_h2_random100_v1/parameters.yaml")
    )
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    (out / "collection_script.py").write_text(Path(__file__).read_text())
    os.environ["ACT_PRETRAINED"] = "0"
    config = load_config(args.config)
    settings = config["eval"]
    assert settings["execution_horizon"] == 2 and settings["policy"] == "act_hold"
    checkpoint = Path(settings["checkpoint"])
    original_hash = digest(checkpoint)
    assert original_hash == "b990a45c2b664f6686e70af5e9ac80248f67b792fc05e589ae86f3f24b351fe8"
    config["eval"].update(episode_ids=[0, 11, 75], phase_diagnostics=True)
    (out / "parameters.json").write_text(json.dumps(config, indent=2))
    (out / "provenance.json").write_text(
        json.dumps(
            dict(
                checkpoint_sha256=original_hash,
                random_set_sha256=digest(config["random_set"]["path"]),
                source_config=str(args.config),
                git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                git_status=subprocess.check_output(["git", "status", "--porcelain"], text=True),
                python=sys.version,
                torch=torch.__version__,
                gpu=torch.cuda.get_device_name(),
                purpose="new explanatory diagnostics, not historical training replay; no original optimizer state",
                selected_prediction_t=[0, 30, 44, 50, 70, 88],
                seed=42,
            ),
            indent=2,
        )
    )
    from mlpj.lift.eval import eval_act_one as runner
    from mlpj.lift.eval import phase_diagnostics as phase

    runtime = runner.PolicyRuntime(Namespace(settings=config, checkpoint=checkpoint))
    model = runtime.model
    (out / "model_inventory.json").write_text(
        json.dumps(
            dict(
                model_args=runtime.ckpt["model_args"],
                checkpoint_keys=list(runtime.ckpt),
                parameters={
                    n: dict(requires_grad=p.requires_grad, **stats(p)) for n, p in model.named_parameters()
                },
                buffers={n: stats(p) for n, p in model.named_buffers()},
                total_parameters=sum(p.numel() for p in model.parameters()),
                trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                modules={n: type(m).__name__ for n, m in model.named_modules()},
            ),
            indent=2,
        )
    )
    trace = TensorTrace(model, out)
    selected = {0, 30, 44, 50, 70, 88}
    active = {"episode": None, "call": 0}

    def before_model(module, inputs):
        t = active["call"] * 2
        active["call"] += 1
        trace.begin(f"ep{active['episode']:04d}_t{t:03d}" if t in selected else None)

    before_handle = model.register_forward_pre_hook(before_model)
    parent = phase.PhaseDiagnostics

    class DetailedPhysics(parent):
        def snapshot(self, obs):
            data = super().snapshot(obs)
            sim = self.env.sim
            data["sim_time"] = float(sim.data.time)
            for name in ["qpos", "qvel", "qacc", "ctrl", "qfrc_actuator", "qfrc_constraint"]:
                data[name] = np.asarray(getattr(sim.data, name)).tolist()
            ctrl = self.env.robots[0].part_controllers["right"]
            data["controller"] = {}
            for name in [
                "goal_pos",
                "goal_ori",
                "ee_pos",
                "ee_ori_mat",
                "ee_pos_vel",
                "ee_ori_vel",
                "J_full",
                "mass_matrix",
                "torques",
                "output_min",
                "output_max",
                "kp",
                "kd",
            ]:
                if hasattr(ctrl, name):
                    val = getattr(ctrl, name)
                    if val is not None:
                        data["controller"][name] = np.asarray(val).tolist()
            data["contacts_detail"] = [
                dict(
                    geom1=int(c.geom1),
                    geom2=int(c.geom2),
                    distance=float(c.dist),
                    position=np.asarray(c.pos).tolist(),
                )
                for c in sim.data.contact[: sim.data.ncon]
            ]
            return data

        def prediction(self, t, *a, **kw):
            super().prediction(t, *a, **kw)
            if t in selected:
                obs = a[-1] if a else kw["obs"]
                folder = out / "observations"
                folder.mkdir(exist_ok=True)
                np.savez_compressed(
                    folder / f"ep{active['episode']:04d}_t{t:03d}.npz",
                    **{k: np.asarray(v) for k, v in obs.items()},
                )

    phase.PhaseDiagnostics = DetailedPhysics
    equivalence = {}
    try:
        for index, ep in enumerate([0, 11, 75]):
            active.update(episode=ep, call=0)
            runner.main(
                Namespace(
                    settings=config,
                    checkpoint=checkpoint,
                    policy="act_hold",
                    initial_states="random",
                    steps=100,
                    index=index,
                    output=out / "rollouts",
                ),
                runtime,
            )
            import csv

            actual = out / "rollouts" / f"episode_{ep:04d}"
            original = Path("outputs/lift/act_lift50_s42_h2_random100_v1") / actual.name
            with (actual / "steps.csv").open() as f:
                a = list(csv.DictReader(f))
            with (original / "steps.csv").open() as f:
                b = list(csv.DictReader(f))
            equivalence[ep] = dict(
                csv_identical=a == b,
                result_identical=json.loads((actual / "result.json").read_text())
                == json.loads((original / "result.json").read_text()),
            )
        (out / "equivalence.json").write_text(json.dumps(equivalence, indent=2))
    finally:
        before_handle.remove()
        phase.PhaseDiagnostics = parent
        trace.close()
    # Independent diagnostic starting from trained weights; never checkpoint.save or resume optimizer.
    model = copy.deepcopy(model)
    model.train()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    from mlpj.lift.train.train_act_lift import LiftDataset, masked_l1

    ckpt = runtime.ckpt
    cfg = ckpt["parameters"]
    train = cfg["train"]
    dataset = LiftDataset(ckpt["train_episode_ids"], ckpt["stats"], 20, (128, 128), "none")
    first_length = sum(path == dataset.samples[0][0] for path, t in dataset.samples)
    indices = [0, 1, 2, first_length - 1, first_length, first_length + 1, first_length + 2, first_length + 3]
    batch = [torch.stack(items).cuda() for items in zip(*(dataset[i] for i in indices))]
    state, images, actions, is_pad = batch
    training_dir = out / "training"
    training_dir.mkdir()
    tracer = TensorTrace(model, training_dir)
    tracer.begin("trained_weight_diagnostic")
    samples = []
    for index in indices:
        path, t = dataset.samples[index]
        with h5py.File(path) as f:
            sample = dict(
                dataset_index=index,
                episode=int(f.attrs["episode_index"]),
                t=t,
                length=len(f["action"]),
                state=f["state"][t].tolist(),
                action=f["action"][t].tolist(),
                raw_images={
                    cam: stats(torch.from_numpy(f[f"images/{cam}"][t])) for cam in ckpt["camera_names"]
                },
            )
        samples.append(sample)
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [p for n, p in model.named_parameters() if p.requires_grad and "backbone" not in n],
                "lr": train["lr"],
            },
            {
                "params": [p for n, p in model.named_parameters() if p.requires_grad and "backbone" in n],
                "lr": train["lr_backbone"],
            },
        ],
        weight_decay=train["weight_decay"],
    )
    try:
        prediction, pad_pred, (mu, logvar) = model(state, images, None, actions, is_pad)
        l1 = masked_l1(prediction.float(), actions.float(), is_pad)
        kl = (-0.5 * (1 + logvar.float() - mu.float().square() - logvar.float().exp())).sum(-1).mean()
        loss = l1 + train["kl_weight"] * kl
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradients_before = {
            n: stats(p.grad) if p.grad is not None else None for n, p in model.named_parameters()
        }
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), train["gradient_clip"], error_if_nonfinite=True
        )
        gradients_after = {
            n: stats(p.grad) if p.grad is not None else None for n, p in model.named_parameters()
        }
        old = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
        optimizer.step()
        updates = {n: stats(p.detach().cpu() - old[n]) for n, p in model.named_parameters()}
        opt = {
            n: {k: stats(v) if torch.is_tensor(v) else v for k, v in optimizer.state[p].items()}
            for n, p in model.named_parameters()
        }
        summary = dict(
            seed=42,
            samples=samples,
            normalization_stats=ckpt["stats"],
            batch_stats={n: stats(v) for n, v in zip(["state", "images", "actions", "is_pad"], batch)},
            l1=float(l1),
            kl=float(kl),
            beta=train["kl_weight"],
            loss=float(loss),
            global_grad_norm_before_clip=float(norm),
            gradients_before=gradients_before,
            gradients_after=gradients_after,
            parameter_updates=updates,
            optimizer_state=opt,
            note="one diagnostic step from trained checkpoint with fresh AdamW; not original update2000/2001",
        )
        (training_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    finally:
        tracer.close()
    assert digest(checkpoint) == original_hash
    (out / "complete.json").write_text(
        json.dumps(
            dict(
                original_checkpoint_unchanged=True, equivalence=equivalence, training_diagnostic_complete=True
            ),
            indent=2,
        )
    )
    finalize_artifacts(out)
    print("DATAFLOW_DIAGNOSTICS_COMPLETE", out)


if __name__ == "__main__":
    with chdir(PROJECT_ROOT):
        main()
