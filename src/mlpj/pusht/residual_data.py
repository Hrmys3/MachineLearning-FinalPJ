"""Residual action chunks relative to the observation's state, not integrated deltas."""
import numpy as np
import torch
from mlpj.pusht.act_data import compute_norm_stats, slice_action_chunk, load_rgb_observation
from mlpj.pusht.act_dataset import PushTACTDataset


def residual_stats(episodes, ids, horizon=50):
    stats=compute_norm_stats(episodes,ids)
    count=0;total=np.zeros(14,dtype=np.float64);squares=total.copy()
    for i in ids:
        state,action=episodes[i]
        for k in range(horizon):
            n=len(state)-k
            if n<=0:break
            values=action[k:].astype(np.float64)-state[:n].astype(np.float64)
            count+=n;total+=values.sum(0);squares+=(values*values).sum(0)
    mean=total/count
    variance=np.maximum((squares-count*mean*mean)/(count-1),0)
    stats['action_mean']=mean.astype(np.float32)
    stats['action_std']=np.maximum(np.sqrt(variance),.01).astype(np.float32)
    return stats


class ResidualDataset(PushTACTDataset):
    def get_at(self,episode_id,timestep):
        state,action=self.episodes[episode_id]
        chunk,mask=slice_action_chunk(action,timestep,self.horizon)
        residual=chunk-state[timestep].astype(np.float32)
        labels=(residual-self.stats['action_mean'])/self.stats['action_std'];labels[mask]=0
        qpos=(state[timestep]-self.stats['qpos_mean'])/self.stats['qpos_std']
        images=load_rgb_observation(self.data_dir/f'episode_{episode_id:07d}.hdf5',timestep)
        return tuple(torch.from_numpy(np.ascontiguousarray(x)) for x in
                     (images,qpos.astype(np.float32),labels.astype(np.float32),mask))
