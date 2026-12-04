"""Download immutable PushT revision and verify every file against Hub metadata."""
import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/pusht/pusht2d/dataset_v1.json')
    parser.add_argument('--receipt', required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    receipt = Path(args.receipt)
    if receipt.exists():
        raise FileExistsError(receipt)
    remote = HfApi().dataset_info(cfg['repo_id'], revision=cfg['revision'], files_metadata=True)
    assert remote.sha == cfg['revision']
    assert len(remote.siblings) == cfg['file_count']
    assert sum(f.size for f in remote.siblings) == cfg['remote_bytes']
    root = Path(snapshot_download(cfg['repo_id'], repo_type='dataset', revision=cfg['revision'],
                                  local_dir=cfg['local_dir'], max_workers=4))
    files = {}
    for f in remote.siblings:
        data = (root / f.rfilename).read_bytes()
        assert len(data) == f.size, f.rfilename
        if f.lfs:
            actual = hashlib.sha256(data).hexdigest()
            expected, algorithm = f.lfs.sha256, 'sha256'
        else:
            actual = hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()
            expected, algorithm = f.blob_id, 'git-blob-sha1'
        assert actual == expected, f.rfilename
        files[f.rfilename] = {'algorithm': algorithm, 'remote_hash': expected,
                              'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps({'revision': remote.sha, 'status': 'passed', 'files': files}, indent=2)+'\n')
    print(f'Verified {len(files)} files at {remote.sha}')


if __name__ == '__main__':
    main()
