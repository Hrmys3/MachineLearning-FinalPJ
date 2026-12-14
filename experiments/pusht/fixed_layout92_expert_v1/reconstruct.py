"""Record a state-feedback expert on the layout reconstructed from episode 92."""
import os, sys, json, math, io, shutil
from argparse import ArgumentParser, Namespace
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / 'fixed_layout92_act_v1'))
from fixed92_paths import EPISODE_92 as demo, ROBODOJO as up, ROOT as repo

parser = ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, required=True, help='new expert run directory')
parser.add_argument('--device-id', type=int, required=True, help='physical GPU index')
parser.add_argument('--gpu-uuid', required=True)
args = parser.parse_args()
if args.device_id < 0:
    parser.error('--device-id must be nonnegative')
out = args.output.resolve()
if out.exists() or args.output.is_symlink():
    raise FileExistsError(args.output)
layout_template = up / 'Assets/Eval_Layout/RoboDojo/arx_x5/0/push_T_8.json'
for path in (demo, layout_template):
    if not path.is_file():
        raise FileNotFoundError(path)

import h5py, numpy as np
from PIL import Image
out.mkdir(parents=True, exist_ok=False)
for path in (here/'driver.py', here/'reconstruct.py', here.parent/'fixed_layout92_act_v1/fixed92_paths.py'):
    shutil.copy2(path, out/path.name)
overlay=out/'upstream'
def mirror(path, dest, skip):
    dest.mkdir()
    for p in path.iterdir():
        if p.name not in skip:
            (dest/p.name).symlink_to(p)
mirror(up,overlay,{'Assets','.git'})
mirror(up/'Assets',overlay/'Assets',{'Eval_Layout'})
d=overlay/'Assets/Eval_Layout/RoboDojo/arx_x5/0'
d.mkdir(parents=True,exist_ok=False)
layout=json.loads(layout_template.read_text())
with h5py.File(demo) as f:
    c=f['vision/cam_head']; k=c['intrinsic_matrix'][:]; e=c['extrinsic_matrix'][0]
    for section,key,z,bar,tip in [('Rigid','t',.780,(171,235),(169,269)),('Geometry','t_cushion',.766,(120,284),(113,324))]:
        def xy(uv):
            ray=e[:3,:3]@(np.linalg.solve(k,[*uv,1])*[1,-1,-1])
            return (e[:3,3]+ray*((z-e[2,3])/ray[2]))[:2]
        a,b=xy(bar),xy(tip)
        yaw=math.atan2(*(b-a)[::-1]); obj=layout[section][key][0]
        obj['default_pos'][:2]=((a+b)/2).tolist();obj['default_ori']=[math.cos(yaw/2),0,0,math.sin(yaw/2)]
        print(key,obj['default_pos'],yaw, 'length', np.linalg.norm(b-a),flush=True)
(d/'push_T_0.json').write_text(json.dumps(layout,indent=2))
os.environ['PUSHT_ROBODOJO_ROOT']=str(overlay)
sys.path.insert(0,str(repo/'scripts/pusht/checks'))
from check_act_eval_link import main
from replay_demo_layout0 import DemoReplay
from driver import Expert
expert=Expert(up)
class Recorder(DemoReplay):
    action_source = 'scripted_simulation_state_feedback'
    scope = 'fixed92 scripted expert using simulator object poses'

    def bind_snapshot(self, snapshot):
        self.snapshot = snapshot

    def call(self,func_name,**kw):
        if func_name=='update_obs':
            i=self.index
            self.obs=kw['obs']['state']
            obs=kw['obs']
            for name,cam in obs['vision'].items():
                stream=io.BytesIO();Image.fromarray(np.asarray(cam['color'])).save(stream,'JPEG',quality=95)
                field='vision/'+name+'/colors'
                if field not in paired: paired.create_dataset(field,(self.length,),dtype=h5py.vlen_dtype(np.dtype('uint8')))
                paired[field][i]=np.frombuffer(stream.getvalue(),np.uint8)
            for key in self.actions:
                field='state/'+key+'s';v=np.asarray(obs['state'][key]).reshape(-1)
                if field not in paired: paired.create_dataset(field,(self.length,len(v)),dtype='f8')
                paired[field][i]=v
            paired.attrs['observations_recorded']=i+1
            paired.flush()
        if func_name=='get_action':
            i=self.index
            seed={k:v[min(i,len(v)-1)].tolist() for k,v in self.actions.items()}
            action=expert.act(i,self.obs,self.snapshot,seed)
            for k,v in action.items():paired['action/'+k+'s'][i]=v
            self.index+=1
            return [action]
        return super().call(func_name,**kw)
r=Recorder(demo)
r.length=600
with h5py.File(out/'paired.hdf5','x') as paired:
    for key,v in r.actions.items(): paired.create_dataset('action/'+key+'s',(600,v.shape[1]),dtype='f8')
    paired['additional_info/frequency']=25
    rc=main(Namespace(
        output=out/'replay', layout_id=0, steps=r.length, device_id=args.device_id,
        gpu_uuid=args.gpu_uuid, evaluation=True, isolate_cuda=True, port=1,
        demo_replay=r, verify_layout_file=True, upstream_checkout=up,
        max_existing_gpu_mib=1024, max_existing_gpu_utilization=0,
    ))
    sys.exit(rc)
