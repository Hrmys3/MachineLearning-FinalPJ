#!/usr/bin/env bash
# Run from the project root after the offline check, on one idle GPU.
set -euo pipefail
: "${POLICY_PYTHON:?}" "${SIM_PYTHON:?}" "${PUSHT_STREAM_HOST:?}" "${PUSHT_GPU_UUID:?}"
checkpoint=${1:?checkpoint directory}
offline=${2:?offline output directory}
dest=${3:?new run directory}
mkdir "$dest"
"$POLICY_PYTHON" - "$offline/results.json" <<'PY'
import json,sys
rows=json.load(open(sys.argv[1]))
assert [r['episode'] for r in rows] == [0,79]
for r in rows:
    assert r['shape']==[50,14]
    for j,(lo,hi) in enumerate(zip(r['min'],r['max'])):
        low,high=(-.2,1.2) if j in (6,13) else (-3.15,3.15)
        assert low <= lo <= hi <= high, (r['episode'], j, lo, hi)
PY
for layout in 5 3 2; do
 run="$dest/layout_$layout"
 mkdir "$run"
 gpu=$PUSHT_GPU_UUID
 read -r idx mem util < <(nvidia-smi -i "$gpu" --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
 [[ $mem -le 64 && $util == 0 && -z $(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader) ]]
 CUDA_VISIBLE_DEVICES="$gpu" XLA_PYTHON_CLIENT_PREALLOCATE=false "$POLICY_PYTHON" scripts/pusht/eval/pi05_server.py --checkpoint "$checkpoint" --protocol "$run/server.json" >"$run/server.log" 2>&1 &
 srv=$!
 trap 'kill "$srv" 2>/dev/null || true; wait "$srv" || true' EXIT
 while [[ ! -s $run/server.json ]]; do kill -0 "$srv"; sleep 2; done
 pids=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
 [[ $pids == "$srv" ]]
 used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
 env -u CUDA_VISIBLE_DEVICES bash scripts/pusht/tools/with_webrtc.sh "$PUSHT_STREAM_HOST" "$SIM_PYTHON" -u scripts/pusht/checks/check_act_eval_link.py --pi05-protocol "$run/server.json" --layout-id "$layout" --gpu-uuid "$gpu" --device-id "$idx" --max-existing-gpu-mib "$((used+16))" --isolate-cuda --port "$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["port"])' "$run/server.json")" --steps 1500 --output "$run/client" > "$run/client.log" 2>&1
 kill "$srv"; wait "$srv" || true
 trap - EXIT
done
