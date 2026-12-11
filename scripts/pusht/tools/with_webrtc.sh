#!/usr/bin/env bash
# Wrap an IsaacLab AppLauncher command; retain its GPU checks and arguments.
set -euo pipefail
if [[ $# -lt 2 ]]; then
    echo "Usage: bash scripts/pusht/tools/with_webrtc.sh CLIENT_REACHABLE_SERVER_IP COMMAND [ARGS...]" >&2
    exit 2
fi
export PUBLIC_IP="$1"
shift
export LIVESTREAM=1
slot=${PUSHT_STREAM_SLOT:-0}
signal_port=49100
media_port=47998
if ((slot >= 2)); then
    signal_port=$((49100 + slot))
    media_port=$((48024 + 24 * (slot - 2)))
fi
printf '[WebRTC] advertised address=%s; signaling TCP %s; media UDP %s\n' "$PUBLIC_IP" "$signal_port" "$media_port" >&2
printf '[WebRTC] host/container port mapping must already be configured; GPU checks remain in the wrapped entry.\n' >&2
exec "$@"
