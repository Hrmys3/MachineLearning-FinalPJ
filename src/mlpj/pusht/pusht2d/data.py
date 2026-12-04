"""Split-scoped uint8 cache with LeRobot-compatible same-index action chunks."""
import hashlib
import json
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
import torch


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


class SplitData:
    def __init__(self, cfg, split_name):
        if split_name not in ('train', 'validation'):
            raise ValueError('Training/diagnostics must not load heldout')
        pin = read_json(cfg['dataset'])
        split = read_json(cfg['split'])
        statistics = read_json(cfg['stats'])
        assert pin['revision'] == split['revision'] == statistics['revision']
        assert sha256(cfg['split']) == statistics['split_sha256']
        assert set(split['train']).isdisjoint(split['validation'])
        assert set(split['heldout']).isdisjoint(split['train'] + split['validation'])
        assert sorted(split['train'] + split['validation'] + split['heldout']) == list(range(206))
        assert statistics['stats']['action']['count'] == 20482
        self.stats = {k: {n: torch.tensor(v[n], dtype=torch.float32) for n in ('mean','std')}
                      for k,v in statistics['stats'].items()}
        for values in self.stats.values():
            assert torch.isfinite(values['mean']).all() and (values['std'] > 0).all()
        root = Path(pin['local_dir'])
        info = read_json(root/'meta/info.json')
        assert info['fps'] == 10 and info['codebase_version'] == 'v2.1'
        self.chunk = cfg['chunk_size']
        self.episodes, self.table, self.hashes = {}, [], {}
        self.ids = split[split_name]
        for eid in self.ids:
            pqpath = root/info['data_path'].format(episode_chunk=eid//1000,episode_index=eid)
            video = root/info['video_path'].format(episode_chunk=eid//1000,episode_index=eid,video_key='observation.image')
            d = pq.read_table(pqpath).to_pydict()
            with av.open(str(video)) as container:
                images = np.stack([f.to_ndarray(format='rgb24') for f in container.decode(video=0)])
            state = np.asarray(d['observation.state'], dtype=np.float32)
            action = np.asarray(d['action'], dtype=np.float32)
            assert images.shape == (len(action),96,96,3)
            assert state.shape == action.shape == (len(action),2)
            assert d['episode_index'] == [eid]*len(action)
            assert d['frame_index'] == list(range(len(action)))
            assert np.isfinite(action).all() and np.isfinite(state).all()
            self.episodes[eid] = (images,state,action)
            self.table.extend((eid,t) for t in range(len(action)))
            for p in (pqpath,video):
                self.hashes[str(p)] = sha256(p)
        # Verify exactly the pinned files audited previously, not just the path names.
        manifest = read_json(cfg['data_manifest'])
        for name, digest in self.hashes.items():
            assert manifest[str(Path(name).relative_to(root))]['sha256'] == digest, name

    def __len__(self):
        return len(self.table)

    def batch(self, indices, device='cuda'):
        images, states, actions, pads = [], [], [], []
        for i in indices:
            eid,t = self.table[int(i)]
            rgb,state,action = self.episodes[eid]
            query = t + np.arange(self.chunk)
            images.append(rgb[t])
            states.append(state[t])
            actions.append(action[np.minimum(query,len(action)-1)])
            pads.append(query >= len(action))
        return {'observation.image': torch.from_numpy(np.stack(images)).permute(0,3,1,2).to(device=device,dtype=torch.float32)/255,
                'observation.state': torch.from_numpy(np.stack(states)).to(device),
                'action': torch.from_numpy(np.stack(actions)).to(device),
                'action_is_pad': torch.from_numpy(np.stack(pads)).to(device)}

    def validation_indices(self):
        return [i for i,(ep,t) in enumerate(self.table) if t in (0,len(self.episodes[ep][2])//2,len(self.episodes[ep][2])-1)]
