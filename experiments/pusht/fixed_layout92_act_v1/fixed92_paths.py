"""Locations shared by the fixed-layout training, expert and evaluation scripts."""

import hashlib
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
ROBODOJO = Path(
    os.environ.get("PUSHT_ROBODOJO_ROOT")
    or os.environ.get("ROBODOJO_ROOT")
    or ROOT / "third_party/pusht/RoboDojo"
).expanduser().resolve()
XPOLICYLAB = ROBODOJO / "XPolicyLab"
EXPERT_RUN = Path(
    os.environ.get("PUSHT_FIXED92_EXPERT_RUN")
    or ROOT / "outputs/pusht/checks/push92_expert_aujnbr8m"
).expanduser().resolve()
EPISODE_92 = ROOT / (
    "data/pusht/robodojo_demos/1127bda94f17/data/RoboDojo/push_T/arx_x5/data/episode_0000092.hdf5"
)


def digest(path):
    """Stream model files on both Python 3.10 (policy) and 3.11 (simulation)."""
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
