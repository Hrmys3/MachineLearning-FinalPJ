"""历史 train50 absolute early B8 模型的离线推理与日志复核。"""
from argparse import Namespace
from hashlib import sha256
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys

import numpy as np
import yaml

from .act_data import ACT_CAMERA_NAMES

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "outputs/pusht/train/train50_absolute_early_b8_v1"
UP = ROOT / "third_party/pusht/RoboDojo/XPolicyLab"
EXPECTED = {
    "parameters.yaml": "d7f5b5942fdc3210f8cb3b45a45ddf21f178bc0c95667f3143ec6bad14e26fba",
    "policy_best.ckpt": "12343364deaa71254148e23bb2c00f570cf663f331ca3962e919a27451ff5020",
    "dataset_stats.pkl": "f133a301b5b56bf4fe55cc392ab5e7b996bba353d1c2b47500ae6ace5862f5e2",
    "sources/xpolicylab.diff": "0b6402c873be78937a9d86ffff9e85281c696c10c666964b273384a06d92b411",
}
KEYS = tuple(f"{side}_{part}_joint_state" for side in ("left", "right") for part in ("arm", "ee"))


def digest(p):
    with Path(p).open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def require(ok, description):
    if not ok:
        raise ValueError(description)


def snapshot(out):
    """从锁定提交导出模型到全新运行目录。子模块工作树不受影响。"""
    require({k: digest(RUN/k) for k in EXPECTED} == EXPECTED, "训练快照或权重哈希不符")
    f = yaml.safe_load((RUN/"parameters.yaml").read_text())
    require(f["budget"] == "train50" and f["stats_episode_ids"] == f["train_episode_ids"]
            and f["action_representation"] == "absolute", "训练预算或动作语义不符")
    model = f["model"]
    require(model["chunk_size"] == 50 and model["dec_layers"] == 7 and not model["temporal_agg"]
            and tuple(model["camera_names"]) == ACT_CAMERA_NAMES, "模型结构或相机顺序不符")
    rev = f["xpolicylab_head"]
    subdir = "policy/ACT/detr"
    files = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", rev, subdir],
                                    cwd=UP, text=True).splitlines()
    src = out/"snapshot"
    for name in files:
        if name.endswith((".py", "/LICENSE")):
            target = src/Path(name).relative_to("policy/ACT")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(subprocess.check_output(["git", "show", f"{rev}:{name}"], cwd=UP))
    patch = RUN/"sources/xpolicylab.diff"
    require(digest(ROOT/"env/pusht/xpolicylab-act-final-layer.patch") == digest(patch),
            "Decoder 补丁与训练时不一致")
    shutil.copy2(patch, src/patch.name)
    subprocess.run(["patch", "--batch", "--fuzz=0", "-p3", "-i", patch.name], cwd=src, check=True)
    patched = src/"detr/models/detr_vae.py"
    require(patched.read_text().count("weight)[-1]") == 2, "未恢复末层 Decoder")
    require("detr" not in sys.modules, "请使用独立 Python 进程")
    sys.path.insert(0, str(src))
    return f, digest(patched)


class HistoricalACT:
    def __init__(self, out, uuid):
        frozen, code_hash = snapshot(out)
        os.environ.update(CUDA_VISIBLE_DEVICES=uuid, ACT_ACTION_DIM="14")
        import torch
        import torchvision
        from detr.act_policy import ACTPolicy
        require(not torch.cuda.is_initialized(), "CUDA 已被其他入口初始化")
        status = subprocess.check_output(["nvidia-smi", "-i", uuid,
            "--query-gpu=uuid,name,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits"], text=True).strip()
        (out/"gpu-before.txt").write_text(status+"\n")
        identity, name, used, total, util = map(str.strip, status.split(","))
        require(identity == uuid and int(used) <= frozen["max_existing_gpu_mib"]
                and int(util) <= frozen["max_existing_gpu_utilization"], status)
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.cuda.set_device(0)
        torch.manual_seed(0)
        torch.cuda.reset_peak_memory_stats()
        # 完整模型会覆盖 backbone 权重，仍显式检查上游构造器依赖的本机缓存。
        cache = Path(torch.hub.get_dir())/"checkpoints/resnet18-f37072fd.pth"
        require(cache.is_file() and digest(cache).startswith("f37072fd"), "缺少原版 ResNet18 缓存")
        model_cfg = dict(frozen["model"])
        self.policy = ACTPolicy(model_cfg, model_cfg=Namespace(**model_cfg))
        state = torch.load(RUN/"policy_best.ckpt", map_location="cpu", weights_only=True)
        self.policy.load_state_dict(state, strict=True)
        self.policy.eval()
        # 只加载上面经过固定 SHA-256 确认的本地训练统计。
        with (RUN/"dataset_stats.pkl").open("rb") as fp:
            self.stats = pickle.load(fp)
        for k in ("qpos_mean", "qpos_std", "action_mean", "action_std"):
            v = self.stats[k]
            require(v.shape == (14,) and np.isfinite(v).all()
                    and (not k.endswith("std") or (v > 0).all()), k)
        self.meta = dict(gpu=uuid, gpu_model=name, torch=str(torch.__version__),
                         torchvision=str(torchvision.__version__), numpy=np.__version__,
                         tf32=False, batch_size=1, seed=0, frozen_sha256=EXPECTED,
                         xpolicylab=frozen["xpolicylab_head"], patched_decoder_sha256=code_hash,
                         training_head=frozen["head"], training_seed=frozen["seed"],
                         train_ids=frozen["train_episode_ids"], model=model_cfg,
                         decoder_output="last of 7", prediction=50, executed=0,
                         training=False, aggregation=False)
        self.calls = 0

    def predict(self, rgb, qpos, capture=None):
        import torch
        require(rgb.shape == (3, 480, 640, 3) and rgb.dtype == np.uint8, "RGB 格式错误")
        require(qpos.shape == (14,) and np.isfinite(qpos).all(), "状态错误")
        s = self.stats
        x = ((qpos-s["qpos_mean"])/s["qpos_std"]).astype(np.float32)
        # 与 adapter 的 moveaxis / 255 后转 FP32 等值，保留通道末尾的内存布局。
        image = np.moveaxis(rgb.astype(np.float32)/255., -1, 1)
        hooks = []
        if capture is not None:
            def inputs(_module, args):
                for k, a in zip(("qpos", "image"), args[:2]):
                    capture[k+"_sha256"] = sha256(a.detach().cpu().numpy().tobytes()).hexdigest()

            last = []
            def layers(_module, _args, out):
                require(tuple(out.shape) == (7, 1, 50, 512), "Decoder 形状不符")
                last.append(out[-1])

            def head(_module, args):
                require(len(last) == 1 and torch.equal(last[0], args[0]), "未使用末层输出")
                capture["verified_last_layer"] = True
            net = self.policy.model
            hooks = [net.register_forward_pre_hook(inputs), net.transformer.register_forward_hook(layers),
                     net.action_head.register_forward_pre_hook(head)]
        try:
            with torch.no_grad():
                pred = self.policy(torch.from_numpy(x).cuda()[None],
                                   torch.from_numpy(image).cuda()[None])[0].cpu().numpy()
        finally:
            for hook in hooks:
                hook.remove()
        require(pred.shape == (50, 14) and np.isfinite(pred).all(), "动作块异常")
        self.calls += 1
        return pred*s["action_std"]+s["action_mean"]


def history_dir(horizon, layout):
    require(horizon in (5, 50) and 0 <= layout < 10, "只允许开发记录")
    return ROOT/f"outputs/pusht/eval/absolute_early_b8_h{horizon}_dev_v1/layout_{layout:02d}/server"


def verify_history(policy, out):
    """重算两个历史运行的真实首帧。分别比较 5 或 50 个被服务端发出的槽位。"""
    rows, chunks, reference = [], [], []
    for h in (50, 5):
        for layout in range(10):
            d = history_dir(h, layout)
            protocol = json.loads((d/"protocol.json").read_text())
            require(protocol["checkpoint_sha256"] == EXPECTED["policy_best.ckpt"]
                    and protocol["stats_sha256"] == EXPECTED["dataset_stats.pkl"]
                    and protocol["execution_horizon"] == h, "历史绑定错误")
            def first_event(key):
                with (d/f"{key}_events.jsonl").open() as fp:
                    return json.loads(next(fp))
            obs, forward = first_event("observation"), first_event("forward")
            with np.load(d/"received_observation.npz", allow_pickle=False) as f:
                rgb = np.stack([f[k] for k in ACT_CAMERA_NAMES])
            for k, a in zip(ACT_CAMERA_NAMES, rgb):
                require(sha256(a.tobytes()).hexdigest() == obs["cameras"][k]["sha256"], k)
            q = np.concatenate([obs["state"][k] for k in KEYS])
            with (d/"action_events.jsonl").open() as fp:
                actions = [json.loads(next(fp)) for _ in range(h)]
            require(all(a["cached_slot"] == i and a["request_index"] == i+1
                        and a["actual_forwards_this_request"] == int(i == 0)
                        for i, a in enumerate(actions)), "历史缓存槽位错误")
            y = np.array([np.concatenate([a["actions"][0][k] for k in KEYS]) for a in actions])
            check = {}
            pred = policy.predict(rgb, q, check)
            diff = np.abs(pred[:h]-y)
            row = dict(horizon=h, layout=layout, mae=diff.mean(), maximum=diff.max(),
                       normalized_image_exact=check["image_sha256"] == forward["image_sha256"],
                       normalized_state_exact=check["qpos_sha256"] == forward["qpos_sha256"],
                       last_layer=check["verified_last_layer"])
            rows.append(row)
            chunks.append(pred)
            reference.append(np.pad(y, ((0, 50-h), (0, 0)), constant_values=np.nan))
    np.savez_compressed(out/"history.npz", predictions=chunks, original=reference)
    result = dict(records=rows, max_abs_error=max(r["maximum"] for r in rows),
                  slots=sum(r["horizon"] for r in rows), tolerance=1e-4)
    result["ok"] = bool(all(r["normalized_state_exact"] and r["normalized_image_exact"]
                            and r["last_layer"] for r in rows) and result["max_abs_error"] <= 1e-4)
    (out/"history.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print("history", result["ok"], result["max_abs_error"], rows[0], flush=True)
    require(result["ok"], "历史重建不一致，请检查 history.json")
    return np.array(chunks[:10])
