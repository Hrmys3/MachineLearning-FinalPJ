#!/usr/bin/env bash
# Run from repository root in a dedicated new directory on one available GPU.
set -euo pipefail
suite=${1:?new suite directory required}
gpu=${2:?GPU UUID required}
exp=experiments/pusht/home_recovery_v1
control=experiments/pusht/fixed_layout92_act_v1
export PUSHT_EVAL_STEPS=1500
mkdir -p "$(dirname "$suite")"
mkdir "$suite"
mkdir "$suite/source"
cp "$exp"/{SNAPSHOT.md,snapshot_probe.py,score_snapshot.py,run_snapshot.sh} "$control"/{fixed92_paths.py,client.py,server.py,push_skill_policy.py,run_development.sh} scripts/pusht/checks/check_act_eval_link.py "$suite/source/"
"${SIM_PYTHON:-python}" - "$suite" "$gpu" <<'PY'
from pathlib import Path
import hashlib
import json
import sys
import subprocess

suite = Path(sys.argv[1])
artifacts = json.loads(Path('configs/pusht/diverse_diagnostic_inputs.json').read_text())['artifacts']
def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()
assert all(digest(Path(p)) == h for p,h in artifacts.items())
params = dict(layout=39, order=['reference','restore1','restore2'], boundary=95, window=32,
              seed=0, gpu=sys.argv[2], artifacts=artifacts,
              git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              source={p.name:digest(p) for p in (suite/'source').iterdir()})
(suite/'parameters.yaml').write_text(json.dumps(params,indent=2)+'\n')
PY
for role in reference restore1 restore2; do
    bash "$control/run_development.sh" 39 outputs/pusht/train/multilayout_diverse_v1/head.npz \
        "$gpu" "$suite/$role" --snapshot-role "$role" > "$suite/$role.log" 2>&1
done
"${SIM_PYTHON:-python}" "$exp/score_snapshot.py" "$suite"
