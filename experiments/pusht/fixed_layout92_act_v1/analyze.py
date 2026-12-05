import os,sys,json,pickle,hashlib,subprocess,argparse
from pathlib import Path
root=Path.cwd()
up=Path('/home/catlab/ml-ws/MachineLearning-FinalPJ/third_party/pusht/RoboDojo/XPolicyLab')
sys.path[:0]=[str(up/'policy/ACT'),str(up.parent),str(up),str(root/'src')]
uuid=sys.argv[1]
os.environ.update(CUDA_VISIBLE_DEVICES=uuid,ACT_ACTION_DIM='14')
import torch,numpy as np,yaml
from detr.act_policy import ACTPolicy
from mlpj.pusht.act_data import load_joint_episodes,compute_norm_stats
from mlpj.pusht.act_dataset import PushTACTDataset
d=root/'outputs/pusht/train/fixed92_fit_v1';base=root/'data/pusht/fixed_layout92_expert_v1'
params=yaml.safe_load((d/'parameters.yaml').read_text())
stats=pickle.loads((d/'dataset_stats.pkl').read_bytes())
e=load_joint_episodes(base,[0]); assert all(np.allclose(stats[k],v) for k,v in compute_norm_stats(e,[0]).items())
used,util=map(int,subprocess.check_output(['nvidia-smi','-i',uuid,'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).split(','))
assert used<=9 and util==0
torch.cuda.init();torch.set_num_threads(4)
cfg=params['model'];policy=ACTPolicy(dict(cfg),model_cfg=argparse.Namespace(**cfg)).cuda().eval()
ds=PushTACTDataset(base,e,[0],stats,50)
records={};sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for name in ['update_500','update_1000','update_1500','last']:
 p=d/f'policy_{name}.ckpt';policy.load_state_dict(torch.load(p,map_location='cpu',weights_only=True))
 rows=[]
 with torch.inference_mode():
  for t in list(range(0,373,10))+[372]:
   im,q,a,pad=ds.get_at(0,t); pred=policy(q[None].cuda(),im[None].cuda())[0].cpu();err=(pred-a)[~pad].abs().numpy();raw=err*stats['action_std'];hold=abs(e[0][0][t]-e[0][1][t:t+len(err)])
   rows.append(dict(t=t,n=len(err),l1=err.mean().item(),first5=err[:5].mean().item(),arm=raw[:,:6].mean().item(),hold=hold[:,:6].mean().item()))
 records[name]=dict(sha256=sha(p),rows=rows)
 print(name,*[round(np.average([r[k] for r in rows],weights=[min(5,r['n']) if k=='first5' else r['n'] for r in rows]),5) for k in ('l1','first5','arm','hold')],flush=True)
(root/'outputs/pusht/fixed92_recipe/offline.json').write_text(json.dumps(records,indent=2))
