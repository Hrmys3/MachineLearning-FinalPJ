#!/usr/bin/env bash
# Run from the repository root, with one free GPU and a connected WebRTC client if desired.
set -euo pipefail
if [[ $# -lt 4 ]]; then
    echo "usage: bash $0 LAYOUT HEAD_NPZ GPU_UUID NEW_RUN_DIR [--decoder-output-layer 0|-1] [--compact-transit] [--act-prior-scale 0|0.15] [--retract-yaw-gate] [--recover-home]" >&2
    exit 2
fi
steps=${PUSHT_EVAL_STEPS:-600}
layout=$1
head_path=$2
gpu=$3
run=$4
if [[ -e "$run" || -L "$run" ]]; then
    echo "Run directory already exists: $run" >&2
    exit 1
fi
shift 4
options=()
client_options=()
local_probe=0
decoder_layer=${PUSHT_FIXED92_DECODER_OUTPUT_LAYER:-}
while (( $# )); do
    case "$1" in
        --decoder-output-layer)
            decoder_layer=${2:?expected 0 or -1}
            shift 2 ;;
        --first-push-probe)
            local_probe=1
            options+=("$1"); client_options+=("$1"); shift ;;
        --snapshot-role)
            client_options+=("$1" "$2"); shift 2 ;;
        --act-prior-scale)
            [[ ${2:-} == 0 || ${2:-} == 0.15 ]] || { echo "expected 0 or 0.15" >&2; exit 2; }
            options+=("$1" "$2")
            shift 2 ;;
        --compact-transit|--retract-yaw-gate|--recover-home)
            options+=("$1")
            shift ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done
if [[ -n $decoder_layer ]]; then
    [[ $decoder_layer == 0 || $decoder_layer == -1 ]] || { echo "expected decoder output layer 0 or -1" >&2; exit 2; }
    options+=(--decoder-output-layer "$decoder_layer")
fi
if (( local_probe )); then
    [[ $layout == 5 && $steps == 200 ]] || exit 2
else
    [[ $steps == 600 || $steps == 1000 || $steps == 1500 ]] || exit 2
fi
ROBODOJO_ROOT=${ROBODOJO_ROOT:-${PUSHT_ROBODOJO_ROOT:-third_party/pusht/RoboDojo}}
export PUSHT_ROBODOJO_ROOT="$ROBODOJO_ROOT"
: "${PUSHT_STREAM_HOST:?Set PUSHT_STREAM_HOST to the reachable server address}"
policy_python=${POLICY_PYTHON:-python}
sim_python=${SIM_PYTHON:-python}
exp=experiments/pusht/fixed_layout92_act_v1
absolute=outputs/pusht/train/fixed92_fit_v1
residual=outputs/pusht/train/fixed92_residual_v1
[[ $layout =~ ^[0-9]$ || ( $steps != 600 && $layout =~ ^(3[0-9]|4[0-9]|5[0-4])$ ) ]]
[[  -f $head_path && -f "$ROBODOJO_ROOT/Assets/Eval_Layout/RoboDojo/arx_x5/0/push_T_${layout}.json" ]]
"$policy_python" -c 'import numpy, torch'
"$sim_python" -c 'from importlib.util import find_spec; assert find_spec("isaacsim")'
read -r used util < <(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
pids=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
if (( used > 64 || util > 0 )) || [[ -n "$pids" ]]; then
    echo "GPU occupied: $gpu ($used MiB, $util%, processes: $pids)" >&2
    exit 1
fi
mkdir -p "$(dirname "$run")"
mkdir "$run"
OPENBLAS_NUM_THREADS=1 "$policy_python" -u "$exp/server.py" --checkpoint-dir "$absolute" \
    --fuse-residual-dir "$residual" --absolute-weight .75 --overlap-targets --local-head "$head_path" \
    --output "$run/server" --gpu-uuid "$gpu" --execution-horizon 1 --max-existing-gpu-mib 64 \
    --max-actions "$steps" --evaluation "${options[@]}" > "$run/server.log" 2>&1 &
srv=$!
trap 'kill -TERM "$srv" 2>/dev/null || true; wait "$srv" || true' EXIT
while [[ ! -s "$run/server/port.json" ]]; do kill -0 "$srv"; sleep 1; done
env -u CUDA_VISIBLE_DEVICES bash scripts/pusht/tools/with_webrtc.sh "$PUSHT_STREAM_HOST" \
    "$sim_python" -u "$exp/client.py" "$run" "$gpu" --execution-horizon 1 --share-policy-gpu \
    --checkpoint-dir "$absolute" --idle-memory-mib 64 --development-layout "$layout" \
    "${client_options[@]}" --steps "$steps" --official-root "$ROBODOJO_ROOT" > "$run/client.log" 2>&1
kill -TERM "$srv"
wait "$srv"
trap - EXIT
"$policy_python" "$exp/summarize_development.py" "$run" --head "$head_path" --official-root "$ROBODOJO_ROOT"
