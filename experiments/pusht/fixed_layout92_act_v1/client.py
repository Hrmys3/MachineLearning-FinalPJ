import sys,json,subprocess,os,runpy
from pathlib import Path
from argparse import ArgumentParser, Namespace
from urllib.parse import urlsplit
from fixed92_paths import EXPERT_RUN as expert, ROBODOJO, ROOT as root, digest
parser=ArgumentParser()
parser.add_argument('run',type=Path)
parser.add_argument('gpu_uuid')
parser.add_argument('--share-policy-gpu', action='store_true')
parser.add_argument('--execution-horizon', type=int, default=5)
parser.add_argument('--checkpoint-dir',type=Path,default=root/'outputs/pusht/train/fixed92_fit_v1')
parser.add_argument('--development-layout', type=int, choices=(*range(10), *range(30,55)))
parser.add_argument('--official-root', type=Path)
parser.add_argument('--idle-memory-mib', type=int, choices=(9,64), default=9)
parser.add_argument('--steps', type=int, choices=(200, 600, 1000, 1500), default=600)
parser.add_argument('--first-push-probe', action='store_true')
parser.add_argument('--snapshot-role', choices=('reference', 'restore1', 'restore2'))
args=parser.parse_args()
if (args.steps == 200) != args.first_push_probe or (args.first_push_probe and args.development_layout != 5):
    parser.error('200 actions are reserved for the layout 5 first-push probe')
probe = None
if args.snapshot_role:
    if args.development_layout != 39:
        parser.error('snapshot fidelity diagnostic requires layout 39')
    sys.path.insert(0, str(root/'experiments/pusht/home_recovery_v1'))
    from snapshot_probe import SnapshotProbe
    probe = SnapshotProbe(args.snapshot_role, args.run.resolve())
if args.steps != 600 and args.development_layout is None:
    parser.error('extended diagnostics require an official development layout')
run=args.run.resolve()
uuid=args.gpu_uuid
if args.development_layout is None:
    up=expert/'upstream'
    layout=up/'Assets/Eval_Layout/RoboDojo/arx_x5/0/push_T_0.json'
    manifest=json.loads((root/'data/pusht/fixed_layout92_expert_v1/manifest.json').read_text())
    if digest(layout) != manifest['layout_sha256']:
        raise ValueError('fixed92 layout differs from the expert manifest')
else:
    if args.official_root is None:
        parser.error('--official-root required for official development layout')
    up = args.official_root.resolve()
    if up == (expert/'upstream').resolve():
        raise ValueError('official layouts require a separate asset root')
os.environ['PUSHT_ROBODOJO_ROOT']=str(up)
server=run/'server'
protocol=json.loads((server/'protocol.json').read_text())
if bool(protocol.get('first_push_probe')) != args.first_push_probe or (args.first_push_probe and protocol['max_actions'] != 200):
    parser.error('first-push client and server binding disagree')
assert protocol['execution_horizon']==args.execution_horizon
memory_limit = 9
if args.share_policy_gpu:
    binding=json.loads((server/'port.json').read_text())
    pid=int(binding['pid'])
    assert protocol['gpu_uuid']==uuid and '--output' in Path(f'/proc/{pid}/cmdline').read_bytes().decode().split('\0')
    before=(server/'gpu-before.txt').read_text().strip().split(',')
    assert before[1].strip()==uuid and int(before[2])<=args.idle_memory_mib and int(before[3])==0
    apps=subprocess.check_output(['nvidia-smi','-i',uuid,'--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True).strip().splitlines()
    if len(apps)!=1 or int(apps[0].split(',')[0])!=pid:
        raise RuntimeError('shared GPU must contain only this run policy process')
    # Allow only the verified server allocation plus the small driver overhead.
    memory_limit=int(apps[0].split(',')[1])+int(before[2])+16
else:
    assert protocol['gpu_uuid']!=uuid
port=urlsplit(json.loads((server/'port.json').read_text())['url']).port
index=int(subprocess.check_output(['nvidia-smi','-i',uuid,'--query-gpu=index','--format=csv,noheader'],text=True))
main=runpy.run_path(str(root/'scripts/pusht/checks/check_act_eval_link.py'))['main']
sys.exit(main(Namespace(
    snapshot_probe=probe, output=run/'client', gpu_uuid=uuid, device_id=index, isolate_cuda=True,
    evaluation=True, layout_id=args.development_layout or 0, verify_layout_file=True,
    upstream_checkout=ROBODOJO if args.development_layout is None else up,
    port=port, steps=args.steps, checkpoint='last', checkpoint_dir=args.checkpoint_dir.resolve(),
    server_protocol=server/'protocol.json', max_existing_gpu_mib=memory_limit,
    max_existing_gpu_utilization=0,
)))
