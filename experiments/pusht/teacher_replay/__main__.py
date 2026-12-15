"""从仓库根目录用 python -m experiments.pusht.teacher_replay 运行。"""

import argparse
import json
from pathlib import Path

import numpy as np

from .protocol import (DATA, FIELDS, LAYOUTS, MODELS, OUTPUT, TEACHERS, checkpoint,
                       plan, teacher_data, teacher_order)


class RecordedCommands:
    action_source = "recorded_sent_command"
    scope = "layout 5, teacher commands, seed 0, 25 Hz"

    def __init__(self, directory):
        self.path = directory / TEACHERS[5]["npz"]
        self.sha256 = TEACHERS[5]["npz_sha256"]
        self.data = teacher_data(directory, 5)
        self.commands = self.data["sent_target"]
        self.length = len(self.commands)
        self.index = 0

    def call(self, func_name, **kwargs):
        if func_name == "reset":
            self.index = 0
        elif func_name == "get_action":
            parts = np.split(self.commands[self.index], [6, 7, 13])
            self.index += 1
            return [dict(zip(FIELDS, [x.tolist() for x in parts], strict=True))]
        elif func_name != "update_obs":
            raise ValueError(func_name)

    def close(self):
        pass


def verify_replay(directory, source):
    raw = json.loads((directory / "result.json").read_text())
    binding = json.loads((directory / "protocol.json").read_text())
    steps = raw["steps"]

    def pack(values):
        return np.concatenate([np.asarray(values[k]).reshape(-1) for k in FIELDS])

    before = steps[0]["before"]["objects"]
    checks = dict(
        native=raw["ok"] and raw["native_task_success"],
        source=binding["demo_sha256"] == source.sha256 and binding["layout_sha256"] == TEACHERS[5]["layout_sha256"],
        order=[s["action_index"] for s in steps] == list(range(1, 461)),
        parity=np.array_equal([pack(s["action"]) for s in steps], source.commands),
        frequency=all(s["physical_steps"] == 10 and abs(s["dt"] * 10 - .04) < 1e-8 for s in steps),
        initial=all(np.allclose(a, source.data[k][0], rtol=0, atol=1e-6) for a, k in (
            (pack(steps[0]["sent_state"]), "qpos_before"), (before["t"], "t_pose_before"),
            (before["target_t"], "target_t_pose_before"))),
    )
    (directory / "replay_checks.json").write_text(json.dumps(checks, indent=2))
    if not all(checks.values()):
        raise RuntimeError(checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    check = sub.add_parser("check")
    check.add_argument("--weights", action="store_true")
    check.add_argument("--root", type=Path, default=OUTPUT)
    replay = sub.add_parser("replay")
    for p in (check, replay):
        p.add_argument("--extracts", type=Path, default=DATA / "teacher_command_extracts")
    train = sub.add_parser("train")
    train.add_argument("--model", choices=("G6", "G7", "G8", "G9", "G10"), default="G6")
    train.add_argument("--data", type=Path)
    evaluate = sub.add_parser("eval")
    evaluate.add_argument("--model", choices=("G5", "G6", "G9", "G10"), default="G6")
    evaluate.add_argument("--root", type=Path, default=OUTPUT)
    evaluate.add_argument("--retrained", action="store_true")
    evaluate.add_argument("--layout", type=int, choices=LAYOUTS, required=True)
    evaluate.add_argument("--steps", type=int, choices=(600, 1000), default=600)
    evaluate.add_argument("--horizon", type=int, choices=(1, 5, 10, 50), default=50)
    for p in (train, replay, evaluate):
        p.add_argument("--output", type=Path, required=True)
    for p in (replay, evaluate):
        p.add_argument("--device-id", type=int, default=0)
        p.add_argument("--gpu-uuid", required=True)
    args = parser.parse_args()
    if args.cmd == "plan":
        print(json.dumps(plan(), indent=2))
    elif args.cmd == "check":
        print("sampling", teacher_order().shape)
        for layout in TEACHERS:
            data = teacher_data(args.extracts, layout)
            print(layout, data["sent_target"].shape, "command != after",
                  np.any(data["sent_target"] != data["qpos_after"], axis=1).sum())
        if args.weights:
            for model in MODELS:
                print(model, checkpoint(model, args.root))
    elif args.cmd == "train":
        from .train import train_model
        train_model(args)
    else:
        from .rollout import rollout
        if args.cmd == "replay":
            args.demo_replay = RecordedCommands(args.extracts.resolve())
            args.steps, args.layout = 460, 5
            rollout(args)
            verify_replay(args.output, args.demo_replay)
        else:
            rollout(args)


if __name__ == "__main__":
    main()
