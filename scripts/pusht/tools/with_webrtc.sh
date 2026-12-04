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
printf '[WebRTC] advertised address=%s; signaling TCP 49100; media UDP 47998\n' "$PUBLIC_IP" >&2
printf '[WebRTC] host/container port mapping must already be configured; GPU checks remain in the wrapped entry.\n' >&2
exec "$@"
