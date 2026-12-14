import os,sys,json,pickle,subprocess,argparse
from pathlib import Path
from fixed92_paths import ROOT as root, XPOLICYLAB as up, digest as sha
sys.path[:0]=[str(up/'policy/ACT'),str(up.parent),str(up),str(root/'src')]
from mlpj.pusht.decoder import add_decoder_argument, configure_decoder, decoder_source, training_layer
parser=argparse.ArgumentParser()
parser.add_argument('gpu_uuid')
parser.add_argument('--checkpoint-dir', type=Path, default=root/'outputs/pusht/train/fixed92_fit_v1')
parser.add_argument('--report', type=Path, default=root/'outputs/pusht/fixed92_recipe/offline.json')
add_decoder_argument(parser)
args=parser.parse_args()
if args.report.exists() or args.report.is_symlink():
 raise FileExistsError(args.report)
uuid=args.gpu_uuid
os.environ.update(CUDA_VISIBLE_DEVICES=uuid,ACT_ACTION_DIM='14')
import yaml
d=args.checkpoint_dir;base=root/'data/pusht/fixed_layout92_expert_v1'
params=yaml.safe_load((d/'parameters.yaml').read_text())
layer=training_layer(d,params,args.decoder_output_layer)
source=decoder_source(up)
import torch,numpy as np
from detr.act_policy import ACTPolicy
from mlpj.pusht.act_data import load_joint_episodes,compute_norm_stats
from mlpj.pusht.act_dataset import PushTACTDataset
stats=pickle.loads((d/'dataset_stats.pkl').read_bytes())
from mlpj.pusht.residual_data import ResidualDataset, residual_stats
rep=params.get('action_representation','absolute')
dataset_class, stats_fn={'absolute':(PushTACTDataset,compute_norm_stats),'residual':(ResidualDataset,residual_stats)}[rep]
e=load_joint_episodes(base,[0])
assert all(np.allclose(stats[k],v) for k,v in stats_fn(e,[0]).items())
assert sha(base/'episode_0000000.hdf5')==params['data_sha256']
used,util=map(int,subprocess.check_output(['nvidia-smi','-i',uuid,'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).split(','))
assert used<=9 and util==0
torch.cuda.init();torch.set_num_threads(4)
cfg=params['model'];policy=ACTPolicy(dict(cfg),model_cfg=argparse.Namespace(**cfg)).cuda().eval()
configure_decoder(policy.model, layer)
ds=dataset_class(base,e,[0],stats,50)
records={}
intermediate = [f'update_{step}' for step in (500, 1000, 1500) if step < params.get('updates', 2000)]
for name in [*intermediate, 'last']:
 p=d/f'policy_{name}.ckpt';policy.load_state_dict(torch.load(p,map_location='cpu',weights_only=True))
 rows=[]
 with torch.inference_mode():
  for t in list(range(0,373,10))+[372]:
   im,q,a,pad=ds.get_at(0,t); pred=policy(q[None].cuda(),im[None].cuda())[0].cpu();err=(pred-a)[~pad].abs().numpy();raw=err*stats['action_std'];hold=abs(e[0][0][t]-e[0][1][t:t+len(err)])
   rows.append(dict(t=t,n=len(err),l1=err.mean().item(),first5=err[:5].mean().item(),arm_first5=raw[:5,:6].mean().item(),arm=raw[:,:6].mean().item(),hold=hold[:,:6].mean().item()))
 records[name]=dict(sha256=sha(p),rows=rows)
 print(name,*[round(np.average([r[k] for r in rows],weights=[min(5,r['n']) if k=='first5' else r['n'] for r in rows]),5) for k in ('l1','first5','arm','hold')],flush=True)
records['metadata']=dict(representation=rep,stats_sha256=sha(d/'dataset_stats.pkl'),parameters_sha256=sha(d/'parameters.yaml'),
                         decoder_output_layer=layer,decoder_source=source)
args.report.parent.mkdir(parents=True, exist_ok=True)
with args.report.open('x') as stream:
    json.dump(records, stream, indent=2)
