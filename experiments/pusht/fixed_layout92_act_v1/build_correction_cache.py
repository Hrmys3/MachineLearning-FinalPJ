"""Cache frozen ACT features and normalized correction targets for layout 92."""
import argparse
import json
import os
import pickle
from pathlib import Path
import subprocess
import sys

from fixed92_paths import ROOT as root, XPOLICYLAB as up, digest

sys.path[:0] = [str(up/'policy/ACT'), str(up.parent), str(up), str(root/'src')]
from mlpj.pusht.decoder import add_decoder_argument, configure_decoder, decoder_source, training_layer

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--gpu-uuid', required=True)
parser.add_argument('--output', required=True, type=Path)
add_decoder_argument(parser)
args = parser.parse_args()
if args.output.exists() or args.output.is_symlink():
    raise FileExistsError(args.output)
import yaml
out = args.output.resolve()
run=root/'outputs/pusht/train/fixed92_fit_v1'
params=yaml.safe_load((run/'parameters.yaml').read_text())
layer = training_layer(run, params, args.decoder_output_layer)
source = decoder_source(up)
out.mkdir(parents=True, exist_ok=False)
gpu = args.gpu_uuid
os.environ.update(CUDA_VISIBLE_DEVICES=gpu, ACT_ACTION_DIM='14')
import numpy as np
import torch
from detr.act_policy import ACTPolicy
from mlpj.pusht.act_data import ACT_CAMERA_NAMES, load_joint_episodes, load_rgb_observation


base = root/'data/pusht/fixed_layout92_expert_v1'
demo = base/'episode_0000000.hdf5'
manifest = json.loads((base/'manifest.json').read_text())
state, target = load_joint_episodes(base,[0])[0]
n = len(target)
assert n == 373 and state.shape == target.shape == (n,14)
assert digest(demo) == manifest['episode_sha256']
used, util = map(int,subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).split(','))
if used > 9 or util: raise RuntimeError('GPU busy')
torch.set_num_threads(4)
torch.manual_seed(0)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
cfg=params['model']
assert params['action_representation']=='absolute' and params['data_sha256']==digest(demo)
assert list(ACT_CAMERA_NAMES)==cfg['camera_names'] and cfg['chunk_size']==50
ckpt=run/'policy_last.ckpt'
stats_path=run/'dataset_stats.pkl'
prior_dir=root/'outputs/pusht/checks/fixed92_fusion_offline_v1'
identity=json.loads((prior_dir/'report.json').read_text())['models']['absolute']
assert identity==dict(checkpoint=digest(ckpt),stats=digest(stats_path))
stats=pickle.loads(stats_path.read_bytes())
model=ACTPolicy(dict(cfg),model_cfg=argparse.Namespace(**cfg)).cuda()
configure_decoder(model.model, layer)
model.load_state_dict(torch.load(ckpt,weights_only=True,map_location='cpu'),strict=True)
model.requires_grad_(False).eval()
features=np.empty((n,50,512),dtype=np.float32)
pred=np.empty((n,50,14),dtype=np.float32)
head=model.model.action_head
captured=[]
def capture(_,args):
    captured.append(args[0].detach())
handle=head.register_forward_pre_hook(capture)
zero_head=torch.nn.Sequential(torch.nn.Linear(512,64),torch.nn.ReLU(),torch.nn.Linear(64,14)).cuda().eval()
torch.nn.init.zeros_(zero_head[-1].weight)
torch.nn.init.zeros_(zero_head[-1].bias)
with torch.inference_mode():
    for t in range(n):
        im=torch.from_numpy(load_rgb_observation(demo,t))[None].cuda()
        q=((state[t]-stats['qpos_mean'])/stats['qpos_std']).astype(np.float32)
        y=model(torch.from_numpy(q)[None].cuda(),im)
        assert len(captured)==1
        h=captured.pop()
        assert h.shape==(1,50,512) and y.shape==(1,50,14)
        # Independently replay the frozen action head, without firing the hook.
        replay=torch.nn.functional.linear(h,head.weight,head.bias)
        assert torch.equal(y,replay) and torch.equal(y,y+zero_head(h))
        features[t]=h[0].cpu().numpy()
        pred[t]=y[0].cpu().numpy()
handle.remove()
assert np.isfinite(features).all() and np.isfinite(pred).all()
idx=np.arange(n)[:,None]+np.arange(50)
valid=idx<n
mean,std=stats['action_mean'],stats['action_std']
raw_pred=pred*std+mean
with np.load(prior_dir/'predictions.npz') as prev:
    np.testing.assert_array_equal(prev['target'],target)
    prior_diff=float(abs(raw_pred-prev['absolute']).max())
    np.testing.assert_allclose(raw_pred,prev['absolute'],atol=1e-5,rtol=1e-5)
labels=np.zeros_like(pred)
labels[valid]=(target[idx[valid]]-mean)/std-pred[valid]
restored=(pred[valid]+labels[valid])*std+mean
max_err=float(abs(restored-target[idx[valid]]).max())
np.testing.assert_allclose(restored,target[idx[valid]],atol=1e-6,rtol=0)
assert np.isfinite(labels).all() and valid[-1].sum()==1 and np.all(labels[~valid]==0)
cache=out/'correction_cache.npz'
np.savez(cache,head_input=features,absolute_pred_norm=pred,correction_norm=labels,is_pad=~valid)
with np.load(cache) as saved:
    for k,v in [('head_input',features),('absolute_pred_norm',pred),('correction_norm',labels),('is_pad',~valid)]:
        np.testing.assert_array_equal(saved[k],v)
j=1
record=dict(ok=True,frames=n,valid_slots=int(valid.sum()),padding=int((~valid).sum()),feature_shape=features.shape,
            decoder_output_layer=layer,decoder_source=source,
            correction_shape=labels.shape,mask='is_pad=True means ignored',first_expert_rad=float(target[0,j]),
            first_absolute_rad=float(raw_pred[0,0,j]),first_correction_norm=float(labels[0,0,j]),
            first_correction_rad=float(labels[0,0,j]*std[j]),roundtrip_max_error=max_err,
            prior_raw_max_diff=prior_diff,zero_head_bitwise_equal=True,checkpoint_sha256=digest(ckpt),
            stats_sha256=digest(stats_path),demo_sha256=digest(demo),cache_sha256=digest(cache),
            abs_action_head='model.model.action_head forward_pre_hook',git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
assert abs(record['first_correction_rad']+1.420)<.002 and record['checkpoint_sha256']==identity['checkpoint']
(out/'report.json').write_text(json.dumps(record,indent=2))
print(json.dumps(record,indent=2))
