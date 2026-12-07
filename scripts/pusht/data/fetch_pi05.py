"""Fetch the pinned RoboDojo ARX X5 inference checkpoint and verify LFS digests."""
import hashlib
import time

import requests
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO = "RoboDojo-Benchmark/RoboDojo"
REV = "7289160159f99f9a65d3dc56921b053e14676326"
PREFIX = "ckpt/RoboDojo/Pi_05/RoboDojo-sim-arx_x5-joint-0/59999"
DEST = Path("data/pusht/pi05") / REV


def fetch_shard(entry):
    target = DEST / entry.path
    if target.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    parts = target.with_suffix(".parts")
    parts.mkdir(exist_ok=True)
    chunk = 32 << 20
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{entry.path}"

    def download(start):
        end = min(start + chunk, entry.size) - 1
        part = parts / str(start)
        if part.exists() and part.stat().st_size == end - start + 1:
            return part
        for attempt in range(6):
            try:
                response = requests.get(url, params={"offset": start, "end": end},
                                        headers={"Range": f"bytes={start}-{end}"}, timeout=(15, 90))
                response.raise_for_status()
                if (response.headers.get("Content-Range") != f"bytes {start}-{end}/{entry.size}"
                        or len(response.content) != end - start + 1):
                    raise ValueError("incomplete range")
                part.write_bytes(response.content)
                return part
            except (requests.RequestException, ValueError):
                if attempt == 5:
                    raise
                time.sleep(2 ** attempt)

    pending = target.with_suffix(".pending")
    digest = hashlib.sha256()
    with ThreadPoolExecutor(max_workers=4) as pool, pending.open("wb") as stream:
        for part in pool.map(download, range(0, entry.size, chunk)):
            block = part.read_bytes()
            digest.update(block)
            stream.write(block)
    if digest.hexdigest() != entry.lfs.sha256:
        raise ValueError(f"checksum mismatch: {entry.path}")
    pending.replace(target)
    for part in parts.iterdir():
        part.unlink()
    parts.rmdir()
    return target


def fetch(entry):
    path = fetch_shard(entry) if entry.size > (64 << 20) else hf_hub_download(REPO, entry.path, repo_type="dataset", revision=REV, local_dir=DEST)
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
