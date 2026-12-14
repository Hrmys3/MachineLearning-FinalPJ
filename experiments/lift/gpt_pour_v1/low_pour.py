"""Generate a fixed action-only counterfactual from the first MovingPour trial."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from run import H, STEPS, parse_block


def vertical_delta(step, amount):
    """Change both arms' world Z commands. Leave the remaining channels intact."""
    if 75 <= step < 140:
        return -amount
    if 156 <= step < 169:
        return 4 * amount
    if 169 <= step < 182:
        return amount
    return 0.


def generate(source, root, amount):
    content = source.read_bytes()
    if source.suffix == ".json":
        # The recorded reference holds one command constant over each five-step block.
        lines = [json.dumps(dict(step_before=i*H, actions=[command]*H, intent="参考动作"))
                 for i, command in enumerate(json.loads(content))]
    else:
        lines = content.splitlines()
    blocks = []
    for line in lines:
        start = len(blocks)*H
        _, actions = parse_block(line, start)
        for j in range(H):
            actions[j, [2, 9]] += vertical_delta(start+j, amount)
        record = dict(step_before=start, intent="参考动作" if not amount else "原轨迹双臂同量调整高度，低位倾倒后抬腕避箱。",
                      actions=actions.tolist())
        encoded = json.dumps(record, ensure_ascii=False)
        parse_block(encoded, start)
        blocks.append(encoded)
    if len(blocks)*H != STEPS:
        raise ValueError("Expected a complete reference episode")
    root.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, root / "low_pour.py")
    meta = dict(reference=str(source), reference_sha256=hashlib.sha256(content).hexdigest(),
                z_command_offset=amount)
    (root / "plan.json").write_text(json.dumps(meta, indent=2))
    (root / "actions.jsonl").write_text("\n".join(blocks)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=Path(__file__).with_name("reference_blocks.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--amount", type=float, required=True)
    args = parser.parse_args()
    generate(args.source, args.output, args.amount)
