import sys,hashlib,json,subprocess,os,runpy
from pathlib import Path
from argparse import ArgumentParser, Namespace
from urllib.parse import urlsplit
root=Path.cwd()
parser=ArgumentParser()
parser.add_argument('run',type=Path)
parser.add_argument('gpu_uuid')
parser.add_argument('--share-policy-gpu', action='store_true')
parser.add_argument('--execution-horizon', type=int, default=5)
parser.add_argument('--checkpoint-dir',type=Path,default=root/'outputs/pusht/train/fixed92_fit_v1')
args=parser.parse_args()
run=args.run.resolve()
uuid=args.gpu_uuid
expert=root/'outputs/pusht/checks/push92_expert_aujnbr8m'
up=expert/'upstream'
layout=up/'Assets/Eval_Layout/RoboDojo/arx_x5/0/push_T_0.json'
manifest=json.loads((root/'data/pusht/fixed_layout92_expert_v1/manifest.json').read_text())
assert hashlib.sha256(layout.read_bytes()).hexdigest()==manifest['layout_sha256']
os.environ['PUSHT_ROBODOJO_ROOT']=str(up)
server=run/'server'
protocol=json.loads((server/'protocol.json').read_text())
assert protocol['execution_horizon']==args.execution_horizon
memory_limit = 9
if args.share_policy_gpu:
    binding=json.loads((server/'port.json').read_text())
    pid=int(binding['pid'])
    assert protocol['gpu_uuid']==uuid and '--output' in Path(f'/proc/{pid}/cmdline').read_bytes().decode().split('\0')
    before=(server/'gpu-before.txt').read_text().strip().split(',')
    assert before[1].strip()==uuid and int(before[2])<=9 and int(before[3])==0
    apps=subprocess.check_output(['nvidia-smi','-i',uuid,'--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True).strip().splitlines()
    if len(apps)!=1 or int(apps[0].split(',')[0])!=pid:
        raise RuntimeError('shared GPU must contain only this run policy process')
    # Allow only the verified server allocation plus the small driver overhead.
    memory_limit=int(apps[0].split(',')[1])+16
else:
    assert protocol['gpu_uuid']!=uuid
port=urlsplit(json.loads((server/'port.json').read_text())['url']).port
index=int(subprocess.check_output(['nvidia-smi','-i',uuid,'--query-gpu=index','--format=csv,noheader'],text=True))
main=runpy.run_path(str(expert/'replay_client.py'))['main']
sys.exit(main(Namespace(output=run/'client',gpu_uuid=uuid,device_id=index,isolate_cuda=True,evaluation=True,layout_id=0,port=port,steps=600,checkpoint='last',checkpoint_dir=args.checkpoint_dir.resolve(),server_protocol=server/'protocol.json',max_existing_gpu_mib=memory_limit,max_existing_gpu_utilization=0)))
