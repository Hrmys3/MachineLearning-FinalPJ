"""Fixed bimanual plans for three moving receivers. No simulator state as input."""
import json
from pathlib import Path

import numpy as np


REFERENCE = Path(__file__).resolve().parent.parent / "gpt_pour_v1" / "reference_blocks.json"


def plan(profile="timed"):
    if profile not in ("timed", "low", "fast"):
        raise ValueError(profile)
    actions = np.repeat(json.loads(REFERENCE.read_text()), 5, axis=0)
    # Bring the two wrists forward together before the first receiver arrives.
    actions[75:140, [2, 9]] -= .022
    actions[75:140, [0, 7]] += .026
    # Replace 20 steps of the one-bin pour with 80 steps of gradual pitch.
    pour = np.tile([.005, .05, .07, 0., .080, 0., 1., .005, -.05, .07, 0., .080, 0., 1.], (80, 1))
    steps = np.concatenate((actions[:140], pour, actions[160:]))
    # Return the pot to the starting region, level it and release.
    steps[220:260, [2, 9]] += .03575
    steps[220:260, [0, 7]] -= .04225
    steps[260:310, [2, 9]] -= .029
    steps[285:305, [4, 11]] -= .020
    if profile != "low":
        # Raise the wrists for clearance over the next rim, then descend away from the rail.
        steps[200:220, [2, 9]] += .105
        steps[235:265, [2, 9]] -= .070
    if profile == "fast":
        # Same total pitch command, front-loaded. All translations remain identical.
        steps[140:180, [4, 11]] += .030
        steps[180:220, [4, 11]] -= .030
    return steps
