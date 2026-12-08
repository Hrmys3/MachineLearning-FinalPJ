#!/usr/bin/env bash
# Run from the repository root. The worktree must resolve the standard diverse assets.
set -euo pipefail
if [[ $# != 3 ]]; then
    echo "usage: $0 GPU_UUID ACCEPTED_SMOKE_DIR NEW_OR_PARTIAL_SUITE_DIR" >&2
    exit 2
fi
gpu=$1
smoke=$2
suite=$3
: "${FAST_RUA_WEIGHTS:?local checkpoint directory}"
: "${FAST_RUA_PYTHON:?isolated transformers interpreter}"
: "${POLICY_PYTHON:?diverse interpreter}"
exp=experiments/pusht/fixed_layout92_act_v1
head=outputs/pusht/train/multilayout_diverse_v1/head.npz
"$POLICY_PYTHON" - "$smoke/result.json" "$FAST_RUA_WEIGHTS/model.safetensors" "$head" <<'PY'
import hashlib, json, sys
from pathlib import Path
smoke = json.loads(Path(sys.argv[1]).read_text())
assert smoke["ok"]
for name, expected in zip(sys.argv[2:], [smoke["weight_sha256"], "21d8379c4f330bb16cdd96910fd161732af33cbb4e1aae6c5c0cc5ee334c95e5"]):
    h = hashlib.sha256()
    with open(name, "rb") as f:
        for block in iter(lambda:f.read(8*1024**2), b""):
            h.update(block)
    assert h.hexdigest() == expected, name
PY
export PUSHT_EVAL_STEPS=1500
mkdir -p "$suite"
for layout in 5 3 2; do
    run="$suite/rua_$layout"
    if [[ -e "$run" ]]; then
        [[ -s "$run/verified.json" ]] || { echo "Incomplete run retained: $run" >&2; exit 1; }
        continue
    fi
    bash "$exp/run_development.sh" "$layout" "$head" "$gpu" "$run"
done
