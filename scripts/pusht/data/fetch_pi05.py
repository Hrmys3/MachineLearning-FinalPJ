"""Fetch the pinned RoboDojo ARX X5 inference checkpoint and verify LFS digests."""
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO = "RoboDojo-Benchmark/RoboDojo"
REV = "7289160159f99f9a65d3dc56921b053e14676326"
PREFIX = "ckpt/RoboDojo/Pi_05/RoboDojo-sim-arx_x5-joint-0/59999"
DEST = Path("data/pusht/pi05") / REV


def fetch(entry):
    path = hf_hub_download(REPO, entry.path, repo_type="dataset", revision=REV, local_dir=DEST)
    with open(path, "rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != entry.lfs.sha256:
        raise ValueError(f"checksum mismatch: {entry.path}")
    print(entry.path, digest, flush=True)


if __name__ == "__main__":
    entries = HfApi().list_repo_tree(REPO, PREFIX, recursive=True, repo_type="dataset", revision=REV)
    files = [e for e in entries if hasattr(e, "lfs") and "/train_state/" not in e.path]
    if len(files) != 18 or sum(e.size for e in files) != 12440992402:
        raise ValueError("unexpected checkpoint manifest")
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, files))
