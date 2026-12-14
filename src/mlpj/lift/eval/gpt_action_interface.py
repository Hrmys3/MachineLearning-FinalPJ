"""Parse one action submission tied to the most recent observation."""
import json

import numpy as np


def parse_block(line, step, horizon):
    request = json.loads(line)
    if not isinstance(request, dict) or request.get("step_before") != step:
        raise ValueError("step_before must match the current observation")
    intent = request.get("intent")
    if not isinstance(intent, str) or not intent.strip():
        raise ValueError("missing intent")
    actions = np.asarray(request.get("actions"))
    if actions.shape != (horizon, 7) or actions.dtype.kind not in "iuf":
        raise ValueError(f"expected {horizon} numeric rows of seven actions")
    if not np.isfinite(actions).all() or np.any(np.abs(actions) > 1):
        raise ValueError("actions must be finite and in [-1,1]")
    return intent, actions.astype(float)
