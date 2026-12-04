"""Offline integrity audit; never modifies downloaded dataset or trains a model."""
import argparse
import hashlib
import json
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/pusht/pusht2d/dataset_v1.json')
    parser.add_argument('--split', default='configs/pusht/pusht2d/splits_v1.json')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    root, out = Path(cfg['local_dir']), Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    info = json.loads((root / 'meta/info.json').read_text())
    assert info['codebase_version'] == cfg['format_version'] == 'v2.1'
    assert info['total_episodes'] == 206 and info['total_frames'] == 25650 and info['fps'] == 10
    permutation = np.random.default_rng(20261204).permutation(206).tolist()
    split = {'revision': cfg['revision'], 'seed': 20261204,
             'algorithm': 'numpy.default_rng(seed).permutation(206); sorted slices',
             'train': sorted(permutation[:166]), 'validation': sorted(permutation[166:186]),
             'heldout': sorted(permutation[186:])}
    split_path = Path(args.split)
    if split_path.exists():
        assert json.loads(split_path.read_text()) == split
    else:
        save(split_path, split)
    episodes = [json.loads(s) for s in (root / 'meta/episodes.jsonl').read_text().splitlines()]
    manifest = {str(p.relative_to(root)): {'bytes': p.stat().st_size, 'sha256': digest(p)}
                for p in sorted(root.rglob('*')) if p.is_file() and '.cache' not in p.parts}
    assert len(manifest) == cfg['file_count'], len(manifest)
    assert sum(v['bytes'] for v in manifest.values()) == cfg['remote_bytes']
    save(out / 'files.json', manifest)
    stats_rows = {'observation.state': [], 'action': []}
    pixel_sum = np.zeros(3, dtype=np.float64)
    pixel_sq = np.zeros(3, dtype=np.float64)
    pixel_count = 0
    rows, offset, selected = [], 0, split['train'][:6]
    sheet = Image.new('RGB', (3 * 192, len(selected) * 216), 'white')
    draw = ImageDraw.Draw(sheet)
    raw = {}
    sampled_rgb = {}
    orientation = []
    for ep in episodes:
        eid, n = ep['episode_index'], ep['length']
        path = root / info['data_path'].format(episode_chunk=eid // 1000, episode_index=eid)
        table = pq.read_table(path).to_pydict()
        assert len(table['index']) == n
        for k, v in table.items():
            assert np.isfinite(np.asarray(v)).all(), (eid, k)
        assert table['index'] == list(range(offset, offset + n))
        assert table['frame_index'] == list(range(n))
        assert table['episode_index'] == [eid] * n and table['task_index'] == [0] * n
        assert np.max(np.abs(np.asarray(table['timestamp']) - np.arange(n)/10)) < 1e-4
        for key in stats_rows:
            values = np.asarray(table[key], dtype=np.float64)
            assert values.shape == (n, 2)
            assert (values >= 0).all() and (values <= 512).all(), (eid, key)
            if eid in split['train']:
                stats_rows[key].append(values)
        assert np.all((np.asarray(table['next.reward']) >= 0) & (np.asarray(table['next.reward']) <= 1))
        video = root / info['video_path'].format(episode_chunk=eid // 1000, episode_index=eid, video_key='observation.image')
        count = 0
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            assert stream.average_rate == 10
            for j, frame in enumerate(container.decode(video=0)):
                rgb = frame.to_ndarray(format='rgb24')
                assert rgb.shape == (96, 96, 3)
                assert abs(float(frame.pts * frame.time_base) - j / 10) < 1e-4
                if eid in split['train']:
                    pixels = rgb.reshape(-1, 3).astype(np.float64) / 255
                    pixel_sum += pixels.sum(0)
                    pixel_sq += np.square(pixels).sum(0)
                    pixel_count += len(pixels)
                if eid in selected and j in [0, n//2, n-1]:
                    sampled_rgb[eid, j] = rgb.copy()
                    col = [0, n//2, n-1].index(j)
                    y = selected.index(eid) * 216
                    sheet.paste(Image.fromarray(rgb).resize((192,192)), (col*192,y+24))
                    draw.text((col*192+4,y+4), f'episode {eid} frame {j}', fill='black')
                    # RoyalBlue pusher centroid; only a diagnostic, not a source correction.
                    mask = (rgb[:,:,2].astype(int) - rgb[:,:,0] > 70) & (rgb[:,:,2].astype(int) - rgb[:,:,1] > 30)
                    yy, xx = np.where(mask)
                    if len(xx):
                        actual = np.array([xx.mean(), yy.mean()])
                        expected = np.asarray(table['observation.state'][j]) * 96/512
                        orientation.append({'episode': eid, 'frame': j,
                            'normal_error_px': float(np.linalg.norm(actual-expected)),
                            'vertical_flip_error_px': float(np.linalg.norm(actual-np.array([expected[0],95-expected[1]])))})
                count += 1
        assert count == n, (eid, count, n)
        rows.append({'episode': eid, 'frames': n, 'done_indices': np.flatnonzero(table['next.done']).tolist(),
                     'success_indices': np.flatnonzero(table['next.success']).tolist(),
                     'last_reward': table['next.reward'][-1], 'max_reward': max(table['next.reward']),
                     'same_final_state': table['observation.state'][-1] == table['observation.state'][-2]})
        if eid in selected:
            raw[eid] = (offset, np.asarray(table['action'], dtype=np.float32))
        offset += n
        if (eid+1) % 25 == 0:
            print(f'audited {eid+1}/206 episodes', flush=True)
    assert offset == 25650
    stats = {}
    for k, values in stats_rows.items():
        a = np.concatenate(values)
        stats[k] = {'mean': a.mean(0).tolist(), 'std': a.std(0).tolist(),
                    'min': a.min(0).tolist(), 'max': a.max(0).tolist(), 'count': len(a)}
    mean = pixel_sum / pixel_count
    stats['observation.image'] = {'mean': mean.reshape(3,1,1).tolist(),
        'std': np.sqrt(pixel_sq/pixel_count - mean**2).reshape(3,1,1).tolist(), 'count_pixels': pixel_count}
    save(out / 'train_stats.json', {'revision': cfg['revision'], 'split_sha256': digest(split_path),
          'method': 'float64 population moments; real training frames only; RGB /255 all pixels', 'stats': stats})
    sheet.save(out / 'train_contact_sheet.png')
    save(out / 'episodes.json', rows)
    # Exercise the actual LeRobot reader and TorchCodec backend, including tail padding.
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset(cfg['repo_id'], root=root, revision=cfg['revision'],
                        delta_timestamps={'action': [i/10 for i in range(100)]}, video_backend='torchcodec')
    checks = 0
    for eid, (start, actions) in raw.items():
        for t in [0, len(actions)//2, len(actions)-1]:
            item = ds[start+t]
            indices = np.minimum(t+np.arange(100), len(actions)-1)
            np.testing.assert_array_equal(item['action'].numpy(), actions[indices])
            np.testing.assert_array_equal(item['action_is_pad'].numpy(), t+np.arange(100) >= len(actions))
            assert tuple(item['observation.image'].shape) == (3,96,96)
            assert item['observation.image'].isfinite().all()
            np.testing.assert_allclose(item['observation.image'].numpy(),
                sampled_rgb[eid,t].transpose(2,0,1).astype(np.float32)/255, atol=1/255, rtol=0)
            checks += 1
    summary = {'status': 'passed', 'revision': cfg['revision'], 'episodes': len(rows), 'frames': offset,
        'files': len(manifest), 'bytes': sum(v['bytes'] for v in manifest.values()),
        'manifest_sha256': digest(out/'files.json'), 'split_sha256': digest(split_path),
        'split_episodes': {k: len(split[k]) for k in ['train','validation','heldout']},
        'split_frames': {k: sum(rows[i]['frames'] for i in split[k]) for k in ['train','validation','heldout']},
        'length_min_median_max': [min(r['frames'] for r in rows), float(np.median([r['frames'] for r in rows])), max(r['frames'] for r in rows)],
        'episodes_with_success_label': sum(bool(r['success_indices']) for r in rows),
        'episodes_with_done_label': sum(bool(r['done_indices']) for r in rows),
        'done_last_two_episodes': sum(r['done_indices'] == [r['frames']-2,r['frames']-1] for r in rows),
        'duplicate_final_state_episodes': sum(r['same_final_state'] for r in rows),
        'episode_max_reward_range': [min(r['max_reward'] for r in rows),max(r['max_reward'] for r in rows)],
        'reader_chunk_checks': checks, 'orientation_diagnostics': orientation,
        'limits': ['Source labels are demonstration metadata, not trained policy success.',
                   'All heldout processing is structural integrity only; visual inspection and chunk checks use train.',
                   'LeRobot upstream metadata stats include all206: training integration must replace stats with train-only values.',
                   'No physical replay or training performed; chunk checks establish reader indexing, not source simulator causality.']}
    save(out / 'summary.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
