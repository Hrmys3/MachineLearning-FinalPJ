"""复用原生评测客户端，在仿真进程首次请求时加载 ACT。"""

import json
import os
import sys

from .protocol import ROBO, ROOT, TEACHERS, checkpoint, sha256, verify


class ActClient:
    """与重放共用原生客户端的本地接口，实时观测由本轮仿真产生。"""

    action_source = "prior_zero_act"
    scope = "development layout ACT rollout"

    def __init__(self, folder, steps, horizon):
        self.path = folder / "policy_last.ckpt"
        self.sha256 = sha256(self.path)
        self.length = steps
        self.horizon = horizon
        self.model = None

    def call(self, func_name, **kwargs):
        if self.model is None:
            from mlpj.pusht.decoder import configure_decoder, pinned_revision
            upstream = ROBO / "XPolicyLab"
            pinned_revision(upstream)
            sys.path[:0] = [str(upstream / "policy/ACT"), str(upstream)]
            os.environ["ACT_ACTION_DIM"] = "14"
            import torch
            import yaml
            from XPolicyLab.policy.ACT.model import Model

            torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
            torch.manual_seed(0)
            folder = self.path.parent
            params = yaml.safe_load((folder / "parameters.yaml").read_text())
            config = dict(params["model"], ckpt_dir=str(folder), device="cuda:0", temporal_agg=False)
            self.model = Model(config)
            configure_decoder(self.model.model.policy.model, -1)
            self.model.model.query_frequency = self.horizon
        if func_name == "reset":
            return self.model.reset()
        if func_name == "update_obs":
            return self.model.update_obs(kwargs["obs"])
        if func_name == "get_action":
            return self.model.get_action()
        raise ValueError(func_name)

    def close(self):
        pass


def rollout(args):
    args.output = args.output.resolve()
    args.layout_id, args.port = args.layout, 1
    args.evaluation = args.verify_layout_file = args.isolate_cuda = True
    args.max_existing_gpu_mib, args.max_existing_gpu_utilization = 64, 0
    if args.layout in TEACHERS:
        verify(ROBO / f"Assets/Eval_Layout/RoboDojo/arx_x5/0/push_T_{args.layout}.json",
               TEACHERS[args.layout]["layout_sha256"])
    if args.cmd == "eval":
        folder = checkpoint(args.model, args.root.resolve(), retrained=args.retrained)
        args.demo_replay = ActClient(folder, args.steps, args.horizon)
        binding = dict(model=args.model, checkpoint_sha256=args.demo_replay.sha256,
                       stats_sha256=sha256(folder / "dataset_stats.pkl"), decoder_output_layer=-1,
                       horizon=args.horizon, steps=args.steps, layout=args.layout)
    sys.path.insert(0, str(ROOT / "scripts/pusht/checks"))
    from check_act_eval_link import main as native_client

    code = native_client(args)
    if args.cmd == "eval":
        (args.output / "act_binding.json").write_text(json.dumps(binding, indent=2))
    if code:
        raise RuntimeError(f"原生客户端执行失败 {args.output}")
