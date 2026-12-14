"""本机单布局整条轨迹 ACT 拟合；从仓库根目录运行。"""
import argparse
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

from fixed92_paths import ROOT as root, XPOLICYLAB as up, digest as file_sha256

sys.path.insert(0, str(root/'src'))
from mlpj.pusht.decoder import add_decoder_argument, configure_decoder, decoder_source

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--gpu-uuid')
parser.add_argument('--output', type=Path)
parser.add_argument('--updates', type=int, default=2000)
parser.add_argument('--action-representation', choices=('absolute', 'residual'), default='absolute')
add_decoder_argument(parser, training=True)
args = parser.parse_args()
if args.output and (args.output.exists() or args.output.is_symlink()):
    raise FileExistsError(args.output)
sys.path[:0] = [str(up/'policy/ACT'), str(up.parent), str(up)]
os.environ['ACT_ACTION_DIM'] = '14'
if args.gpu_uuid:
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_uuid
import numpy as np
import torch
import yaml
from detr.act_policy import ACTPolicy
from detr.main import get_args_parser
from mlpj.pusht.act_data import ACT_CAMERA_NAMES, compute_norm_stats, load_joint_episodes
from mlpj.pusht.act_dataset import PushTACTDataset
from mlpj.pusht.act_training import valid_act_losses

data = root/'data/pusht/fixed_layout92_expert_v1'
digest = file_sha256(data/'episode_0000000.hdf5')
if digest != 'ffa4a476d3b5996c555ff511a7ac9aa362b0639f2a23a936c87a666c5b9a158c':
    raise ValueError('示范文件校验失败')
episodes = load_joint_episodes(data,[0])
if args.action_representation == 'residual':
    from mlpj.pusht.residual_data import ResidualDataset, residual_stats
    stats = residual_stats(episodes, [0], horizon=50)
    ds = ResidualDataset(data, episodes, [0], stats, horizon=50)
else:
    stats = compute_norm_stats(episodes, [0])
    ds = PushTACTDataset(data, episodes, [0], stats, horizon=50)
for t in (0,186,372):
    image,q,a,pad = ds.get_at(0,t)
    assert image.shape==(3,3,480,640) and q.shape==(14,) and a.shape==(50,14)
    assert (~pad).sum()==min(50,373-t)
    valid = int((~pad).sum())
    restored = a[:valid].numpy() * stats['action_std'] + stats['action_mean']
    if args.action_representation == 'residual':
        restored += episodes[0][0][t]
    np.testing.assert_allclose(restored, episodes[0][1][t:t+valid], atol=1e-6)
print('DATA_OK', args.action_representation, digest, flush=True)
if not args.gpu_uuid and not args.output:
    sys.exit(0)
if not args.output or not args.gpu_uuid or args.updates < 1:
    parser.error('训练需要 --output、--gpu-uuid 和正数更新次数')
source = decoder_source(up)
out = args.output.resolve()
row = subprocess.check_output(['nvidia-smi','-i',args.gpu_uuid,'--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
uuid,used,util = map(str.strip,row.strip().split(','))
if uuid != args.gpu_uuid or int(used)>9 or int(util)!=0:
    raise RuntimeError('GPU 不空闲：'+row)
out.mkdir(parents=True,exist_ok=False)
torch.cuda.set_device(0)
torch.manual_seed(0)
rng = np.random.default_rng(0)
cfg = get_args_parser().parse_args(['--ckpt_dir',str(out),'--policy_class','ACT','--bench_name','RoboDojo','--task_name','push_T','--seed','0','--num_epochs','1'])
settings = dict(lr=1e-5,lr_backbone=1e-5,kl_weight=10,chunk_size=50,hidden_dim=512,dim_feedforward=3200,backbone='resnet18',enc_layers=4,dec_layers=7,nheads=8,batch_size=2,camera_names=list(ACT_CAMERA_NAMES))
for key,value in settings.items():
    setattr(cfg,key,value)
(out/'parameters.yaml').write_text(yaml.safe_dump(dict(
    model=vars(cfg), action_representation=args.action_representation, data_sha256=digest,
    updates=args.updates, scope='single demonstration fit',
    decoder_output_layer=args.decoder_output_layer, decoder_source=source)))
with (out/'dataset_stats.pkl').open('wb') as f:
    pickle.dump(stats,f)
policy = ACTPolicy(settings,model_cfg=cfg).cuda().train()
configure_decoder(policy.model, args.decoder_output_layer)
optimizer = policy.configure_optimizers()
for step in range(1,args.updates+1):
    starts=rng.integers(len(episodes[0][0]),size=2)
    images,qpos,actions,mask=torch.utils.data.default_collate([ds.get_at(0,int(t)) for t in starts])
    mask=mask.cuda()
    loss=valid_act_losses(policy(qpos.cuda(),images.cuda(),actions.cuda(),mask),mask,kl_weight=10)
    optimizer.zero_grad()
    loss['loss'].backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(),1.0,error_if_nonfinite=True)
    optimizer.step()
    if step==1 or step%50==0:
        print(step,{key:float(val.detach()) for key,val in loss.items()},flush=True)
    if step%500==0 and step<args.updates:
        torch.save(policy.state_dict(),out/f'policy_update_{step}.ckpt')
torch.save(policy.state_dict(),out/'policy_last.ckpt')
