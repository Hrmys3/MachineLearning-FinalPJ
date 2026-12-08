"""Verify checkpoint, selector parity and one real decision from a saved control frame."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from fast_rua_selector import FastRuaSelector
from push_skill_policy import PushPolicy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "python", "control", "head", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    h = hashlib.sha256()
    with (args.weights/"model.safetensors").open("rb") as f:
        for b in iter(lambda: f.read(8*1024**2), b""):
            h.update(b)
    expected = "9df2b14eab3608b60ad6dbdf07471ec4c2b64304561edd988aeeeb713123aab2"
    if h.hexdigest() != expected:
        raise ValueError("weight SHA256 mismatch")
    with (args.control/"action_events.jsonl").open() as f:
        event = json.loads(next(f))
    with (args.control/"observation_events.jsonl").open() as f:
        obs = json.loads(next(f))
    assert event["observation_sequence"] == obs["sequence"] == 1
    original = event["components"]["push_skill"]
    with np.load(args.control/"received_observation.npz") as data:
        images = dict(data)
    for k, img in images.items():
        assert hashlib.sha256(img.tobytes()).hexdigest() == obs["cameras"][k]["sha256"]
    policy = PushPolicy.__new__(PushPolicy)
    with np.load(args.head) as data:
        policy.model = dict(data)
    policy.reset()
    policy.block, policy.pad = (np.asarray(original[k]) for k in ("block","pad"))
    policy.selector = None
    policy.feedback = False
    policy.plan()
    assert policy.last_mode == original["mode"] and policy.side == original["arm"]
    args.output.mkdir(parents=True, exist_ok=False)
    policy.strokes = 0
    policy.images, policy.state = images, obs["state"]
    policy.selector = FastRuaSelector(str(args.python), args.weights, args.output/"decisions")
    policy.plan()
    result = dict(ok=True, weight_sha256=expected, release_id=original["mode"], selected=policy.last_mode,
                  source=str(args.control.resolve()), camera_hashes=obs["cameras"])
    (args.output/"result.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__ == "__main__":
    main()
