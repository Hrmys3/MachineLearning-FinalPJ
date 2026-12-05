"""Extend a trusted ACT checkpoint's update budget using the original training loop."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from mlpj.pusht.pusht2d.bootstrap import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True, help='Original training configuration')
    parser.add_argument('--resume-from', type=Path, required=True)
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--total-updates', required=True, type=int)
    parser.add_argument('--output', required=True)
    parser.add_argument('--stop-after-update', type=int, help='Optional cumulative stopping point')
    args = parser.parse_args()
    original = json.loads(args.config.read_text())
    if args.total_updates <= original['updates']:
        parser.error('Total updates must extend the original budget')
    with args.resume_from.open('rb') as stream:
        checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
    if checksum != args.sha256:
        parser.error('Checkpoint SHA256 mismatch')
    out = prepare(args.output)
    from mlpj.pusht.pusht2d import runtime

    extended = dict(original, updates=args.total_updates)
    runtime.write_json(out/'training_config.json', extended)
    (out/'extension_source.py').write_bytes(Path(__file__).read_bytes())
    restore = runtime.restore

    def restore_parent(path, model, optimizer, sampler, cfg):
        if cfg != extended or path != args.resume_from:
            raise ValueError('Unexpected continuation configuration or checkpoint')
        update, extra = restore(path, model, optimizer, sampler, original)
        runtime.write_json(out/'continuation.json', {
            'parent_checkpoint': str(path), 'sha256': checksum, 'start_update': update,
            'parent_config': original, 'total_updates': args.total_updates,
        })
        return update, extra

    # Only the incoming checkpoint belongs to the original budget. The loop,
    # output signatures and subsequent resumes all use the extended config.
    with patch.object(runtime, 'restore', restore_parent):
        runtime.train(extended, out, args.stop_after_update, args.resume_from)


if __name__ == '__main__':
    main()
