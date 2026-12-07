"""Serve the accepted ARX X5 checkpoint on loopback for one development rollout."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
ROBO = ROOT / "third_party/pusht/RoboDojo"
POLICY = ROBO / "XPolicyLab/policy/Pi_05"


async def serve(args):
    sys.path[:0] = list(map(str, [POLICY, POLICY / "openpi/src", ROBO, ROBO / "XPolicyLab"]))
    import yaml
    from model import Model
    from client_server.ws.model_server import PolicyServer, PolicyServerConfig

    cfg = yaml.safe_load((POLICY / "deploy.yml").read_text())
    cfg.update(task_name="push_T", env_cfg_type="arx_x5", model_path=str(args.checkpoint.resolve()))
    model = Model(cfg)
    server = PolicyServer(model, PolicyServerConfig(host="127.0.0.1", port=0))
    await server.start()
    protocol = dict(policy="Pi_05", pid=os.getpid(), port=int(server.url.rsplit(":", 1)[1]),
                    checkpoint=cfg["model_path"], gpu=os.environ["CUDA_VISIBLE_DEVICES"])
    temp = args.protocol.with_suffix(".tmp")
    temp.write_text(json.dumps(protocol))
    temp.replace(args.protocol)
    await asyncio.Event().wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    asyncio.run(serve(parser.parse_args()))
