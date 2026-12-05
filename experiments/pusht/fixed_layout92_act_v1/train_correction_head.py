import argparse
import hashlib
import json
import pickle
from pathlib import Path
import torch
from torch import nn
import numpy as np

parser = argparse.ArgumentParser(description='Fit the fixed-layout ACT correction head from frozen features.')
parser.add_argument('--output', required=True, type=Path)
parser.add_argument('--cache', required=True, type=Path)
args = parser.parse_args()
out = args.output
out.mkdir(parents=True, exist_ok=False)
base = Path('outputs/pusht/train/fixed92_fit_v1')
cache = args.cache
report = json.loads((cache/'report.json').read_text())
def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

assert report['ok'] and digest(cache/'correction_cache.npz') == report['cache_sha256']
assert digest(base/'dataset_stats.pkl') == report['stats_sha256']
assert digest(base/'policy_last.ckpt') == report['checkpoint_sha256']
with np.load(cache/'correction_cache.npz') as data:
    x=torch.from_numpy(data['head_input'])
    label=torch.from_numpy(data['correction_norm'])
    raw_base=torch.from_numpy(data['absolute_pred_norm'])
    valid=~torch.from_numpy(data['is_pad'])
with (base/'dataset_stats.pkl').open('rb') as f:
    std=torch.as_tensor(pickle.load(f)['action_std'])
assert valid[:,0].all() and valid.sum().item()==17425
torch.set_num_threads(4)
torch.manual_seed(0)
def new_head():
    return nn.Sequential(nn.Linear(512,64),nn.ReLU(),nn.Linear(64,14))
head=new_head()
nn.init.zeros_(head[-1].weight)
nn.init.zeros_(head[-1].bias)
opt=torch.optim.AdamW(head.parameters(),lr=1e-3,weight_decay=.01)
@torch.inference_mode()
def evaluate(step):
    correction=head(x[:,0])
    error=(correction-label[:,0])*std
    left=error[:,:6].abs()
    cmd=(raw_base[:,0]+correction)*std
    row=dict(step=step,first_frame_left_j2_signed_rad=error[0,1].item(),
             left_all_mae_rad=left.mean().item(),left_start_mae_rad=left[:30].mean().item(),
             left_push_mae_rad=left[98:257].mean().item(),right_all_mae_rad=error[:,7:13].abs().mean().item(),
             gripper_mae_left_right=error[:,[6,13]].abs().mean(0).tolist(),
             left_target_jump_p95_rad=torch.quantile(cmd.diff(dim=0)[:,:6].abs().amax(1),.95).item())
    with (out/'metrics.jsonl').open('a') as f:
        f.write(json.dumps(row)+'\n')
    print(row,flush=True)
    return row
first=evaluate(0)
assert abs(first['first_frame_left_j2_signed_rad']-1.419792)<1e-5
assert abs(first['left_start_mae_rad']-.412332)<1e-5 and abs(first['left_push_mae_rad']-.115898)<1e-5
for step in range(1,1001):
    idx=torch.randint(len(x),(32,))
    err=(head(x[idx])-label[idx]).abs()
    loss=.5*err[:,0].mean()+.5*err[valid[idx]].mean()
    assert torch.isfinite(loss)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step%100==0:
        last=evaluate(step)
path=out/'correction_head_last.pt'
params=dict(architecture=[512,64,14],activation='ReLU',updates=1000,seed=0,batch_size=32,lr=.001,
            weight_decay=.01,first_action_loss_weight=.5,base_checkpoint_sha256=report['checkpoint_sha256'],
            stats_sha256=report['stats_sha256'],cache_sha256=report['cache_sha256'])
torch.save(dict(head_state_dict=head.state_dict(),**params),path)
loaded=new_head().eval()
loaded.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['head_state_dict'],strict=True)
with torch.inference_mode():
    assert torch.equal(loaded(x),head(x))
assert digest(base/'policy_last.ckpt')==report['checkpoint_sha256']
(out/'result.json').write_text(json.dumps(dict(ok=True,baseline=first,final=last,reload_exact=True,
    head_sha256=digest(path),**params),indent=2))
