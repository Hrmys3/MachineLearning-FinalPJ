import os,sys,json,pickle,hashlib,subprocess,argparse
from pathlib import Path
root=Path.cwd()
up=Path('/home/catlab/ml-ws/MachineLearning-FinalPJ/third_party/pusht/RoboDojo/XPolicyLab')
sys.path[:0]=[str(up/'policy/ACT'),str(up.parent),str(up),str(root/'src')]
parser=argparse.ArgumentParser()
parser.add_argument('gpu_uuid')
parser.add_argument('--checkpoint-dir', type=Path, default=root/'outputs/pusht/train/fixed92_fit_v1')
parser.add_argument('--report', type=Path, default=root/'outputs/pusht/fixed92_recipe/offline.json')
args=parser.parse_args()
if args.report.exists():
 raise FileExistsError(args.report)
uuid=args.gpu_uuid
os.environ.update(CUDA_VISIBLE_DEVICES=uuid,ACT_ACTION_DIM='14')
import torch,numpy as np,yaml
from detr.act_policy import ACTPolicy
from mlpj.pusht.act_data import load_joint_episodes,compute_norm_stats
from mlpj.pusht.act_dataset import PushTACTDataset
d=args.checkpoint_dir;base=root/'data/pusht/fixed_layout92_expert_v1'
params=yaml.safe_load((d/'parameters.yaml').read_text())
stats=pickle.loads((d/'dataset_stats.pkl').read_bytes())
from mlpj.pusht.residual_data import ResidualDataset, residual_stats
rep=params.get('action_representation','absolute')
dataset_class, stats_fn={'absolute':(PushTACTDataset,compute_norm_stats),'residual':(ResidualDataset,residual_stats)}[rep]
e=load_joint_episodes(base,[0])
assert all(np.allclose(stats[k],v) for k,v in stats_fn(e,[0]).items())
assert hashlib.sha256((base/'episode_0000000.hdf5').read_bytes()).hexdigest()==params['data_sha256']
used,util=map(int,subprocess.check_output(['nvidia-smi','-i',uuid,'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).split(','))
assert used<=9 and util==0
torch.cuda.init();torch.set_num_threads(4)
cfg=params['model'];policy=ACTPolicy(dict(cfg),model_cfg=argparse.Namespace(**cfg)).cuda().eval()
ds=dataset_class(base,e,[0],stats,50)
records={};sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for name in ['update_500','update_1000','update_1500','last']:
 p=d/f'policy_{name}.ckpt';policy.load_state_dict(torch.load(p,map_location='cpu',weights_only=True))
 rows=[]
 with torch.inference_mode():
  for t in list(range(0,373,10))+[372]:
   im,q,a,pad=ds.get_at(0,t); pred=policy(q[None].cuda(),im[None].cuda())[0].cpu();err=(pred-a)[~pad].abs().numpy();raw=err*stats['action_std'];hold=abs(e[0][0][t]-e[0][1][t:t+len(err)])
   rows.append(dict(t=t,n=len(err),l1=err.mean().item(),first5=err[:5].mean().item(),arm_first5=raw[:5,:6].mean().item(),arm=raw[:,:6].mean().item(),hold=hold[:,:6].mean().item()))
 records[name]=dict(sha256=sha(p),rows=rows)
 print(name,*[round(np.average([r[k] for r in rows],weights=[min(5,r['n']) if k=='first5' else r['n'] for r in rows]),5) for k in ('l1','first5','arm','hold')],flush=True)
records['metadata']=dict(representation=rep,stats_sha256=sha(d/'dataset_stats.pkl'),parameters_sha256=sha(d/'parameters.yaml'))
args.report.write_text(json.dumps(records,indent=2))
