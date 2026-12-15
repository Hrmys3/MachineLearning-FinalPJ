"""03i 三条教师轨迹及 03f/03g 的受控训练。"""

from argparse import Namespace
from collections import deque
import json
import os
import pickle
import random
import sys

import numpy as np

from .protocol import (DATA, MODELS, OFFICIAL, ROBO, ROOT, SPEC, TEACHERS, draw_order, fixed_order,
                       sha256, teacher_order, verify)


def prepare(model, data):
    from mlpj.pusht.act_data import load_joint_episodes

    if model == "G6":
        ids = list(TEACHERS)
        for e, row in TEACHERS.items():
            verify(data / f"episode_{e:07d}.hdf5", row["source_sha256"])
        episodes = load_joint_episodes(data, ids)
        return episodes, teacher_order(), ("G5", "G6")
    if model in ("G7", "G8"):
        episodes = load_joint_episodes(data, [0])
        if len(episodes[0][0]) != 373:
            raise ValueError("03f 需要固定布局 92 的 373 步成功示范")
        return episodes, fixed_order(model == "G8"), (model,)
    ids = OFFICIAL["train"]
    for row in OFFICIAL["episodes"]:
        if row["episode_id"] in ids:
            verify(data / f"episode_{row['episode_id']:07d}.hdf5", row["sha256"])
    episodes = load_joint_episodes(data, ids)
    for q, action in episodes.values():
        if np.max(np.abs(action[:-1] - q[1:])) > 1e-6:
            raise ValueError("官方下一状态代理标签与记录不符")
    points = [(e, t) for e in ids for t in range(len(episodes[e][0]))]
    return episodes, draw_order(points, 20000, 8), (model,)


def train_model(args):
    os.environ["ACT_ACTION_DIM"] = "14"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    upstream = ROBO / "XPolicyLab"
    sys.path[:0] = [str(ROOT / "src"), str(upstream / "policy/ACT"), str(upstream), str(ROBO)]
    from mlpj.pusht.act_data import compute_norm_stats
    from mlpj.pusht.act_dataset import PushTACTDataset
    from mlpj.pusht.decoder import configure_decoder, pinned_revision
    import torch
    from torchvision.transforms import Normalize
    import yaml

    revision = pinned_revision(upstream)
    data = args.data or DATA / MODELS[args.model]["directory"].split("/")[0]
    episodes, order, models = prepare(args.model, data)
    stats = compute_norm_stats(episodes, episodes)
    dataset = PushTACTDataset(data, episodes, episodes, stats, horizon=50)
    if not (torch.hub.get_dir() and
            (ROOT / torch.hub.get_dir() / "checkpoints/resnet18-f37072fd.pth").is_file()):
        raise FileNotFoundError("请先按仓库说明准备 ResNet18 缓存")
    from detr.act_policy import ACTPolicy

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    np.save(root / "sampling.npy", order)
    beta = 10.0 if args.model in ("G6", "G9") else 0.0
    cfg = dict(SPEC["architecture"], kl_weight=beta, batch_size=order.shape[1])
    runtime = dict(cfg, ckpt_dir=str(root))
    policy = ACTPolicy(runtime, Namespace(**runtime)).cuda()
    configure_decoder(policy.model, -1)
    if not beta:
        policy.model.latent_out_proj.register_forward_pre_hook(lambda _, x: (torch.zeros_like(x[0]),))
    optimizer = policy.configure_optimizers()
    normalize = Normalize([.485, .456, .406], [.229, .224, .225])
    nodes = {MODELS[m]["update"]: m for m in models}
    spec = dict(model=cfg, optimizer="AdamW", decoder_output_layer=-1, xpolicylab_head=revision,
                train_ids=list(episodes), updates=len(order), milestones=list(nodes), beta_kl=beta,
                sampling_sha256=sha256(root / "sampling.npy"), action_representation="absolute",
                input_sha256={e: sha256(data / f"episode_{e:07d}.hdf5") for e in episodes})
    recent = deque(maxlen=200)
    policy.train()
    with (root / "training.jsonl").open("w") as log:
        for step, batch in enumerate(order, 1):
            values = [dataset.get_at(int(e), int(t)) for e, t in batch]
            rgb, q, labels, pad = (torch.stack(items).cuda() for items in zip(*values, strict=True))
            optimizer.zero_grad(set_to_none=True)
            pred, _, (mu, logvar) = policy.model(q, normalize(rgb), None, labels, pad)
            action = (pred - labels).abs()[~pad].mean()
            kl = (-.5 * (1 + logvar - mu.square() - logvar.exp())).sum(-1).mean()
            loss = action + beta * kl
            if not torch.isfinite(loss).item():
                raise ValueError("训练损失异常")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1., foreach=False, error_if_nonfinite=True)
            optimizer.step()
            recent.append(action.item())
            log.write(json.dumps(dict(update=step, action=recent[-1], kl=kl.item())) + "\n")
            if step in nodes:
                model = nodes[step]
                folder = root / MODELS[model]["directory"]
                folder.mkdir(parents=True)
                torch.save(policy.state_dict(), folder / "policy_last.ckpt")
                (folder / "dataset_stats.pkl").write_bytes(pickle.dumps(stats))
                (folder / "parameters.yaml").write_text(yaml.safe_dump(spec))
                result = dict(ok=True, model=model, update=step, train_l1_last200=float(np.mean(recent)),
                              checkpoint_sha256=sha256(folder / "policy_last.ckpt"),
                              stats_sha256=sha256(folder / "dataset_stats.pkl"),
                              parameters_sha256=sha256(folder / "parameters.yaml"))
                (folder / "result.json").write_text(json.dumps(result, indent=2))
                log.flush()
