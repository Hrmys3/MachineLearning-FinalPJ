import os, sys, json, math, io
from pathlib import Path
import h5py, numpy as np
from PIL import Image
out=Path(__file__).resolve().parent
repo=out.parents[3]
up=Path('/home/catlab/ml-ws/MachineLearning-FinalPJ/third_party/pusht/RoboDojo')
demo=next((up.parents[2]/'data/pusht/robodojo_demos').glob('*/data/RoboDojo/push_T/arx_x5/data/episode_0000092.hdf5'))
overlay=out/'upstream'
def mirror(path, dest, skip):
    dest.mkdir(exist_ok=True)
    for p in path.iterdir():
        if p.name not in skip and not (dest/p.name).exists() and not (dest/p.name).is_symlink():
            (dest/p.name).symlink_to(p)
mirror(up,overlay,{'Assets','.git'})
mirror(up/'Assets',overlay/'Assets',{'Eval_Layout'})
d=overlay/'Assets/Eval_Layout/RoboDojo/arx_x5/0'
d.mkdir(parents=True,exist_ok=True)
layout=json.loads((up/'Assets/Eval_Layout/RoboDojo/arx_x5/0/push_T_8.json').read_text())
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
from replay_demo_layout0 import DemoReplay
source=(repo/'scripts/pusht/checks/check_act_eval_link.py').read_text().replace('Path(__file__).resolve().parents[3]',repr(repo).replace('PosixPath','Path')).replace('        env.reset([layout_id])','        env.seed_manager.seed_info[layout_id]["scene_layout"] = str(layout_path)\n        env.reset([layout_id])')
source=source.replace('        initial_coverage =', '        assert np.linalg.norm(np.array(initial_t[:2])-np.array('+repr(layout['Rigid']['t'][0]['default_pos'][:2])+')) < 0.002\n        assert np.linalg.norm(np.array(initial_pad[:2])-np.array('+repr(layout['Geometry']['t_cushion'][0]['default_pos'][:2])+')) < 0.002\n        initial_coverage =')
source=source.replace('        tracker = CoverageTracker','        if replay is not None: replay.snapshot=snapshot\n        tracker = CoverageTracker')
(out/'replay_client.py').write_text(source)
sys.path.insert(0,str(out))
from driver import Expert
expert=Expert(up)
import runpy
main=runpy.run_path(str(out/'replay_client.py'))['main']
from argparse import Namespace
class Recorder(DemoReplay):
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
    rc=main(Namespace(output=out/'replay',layout_id=0,steps=r.length,device_id=7,gpu_uuid='GPU-e8725982-03c6-e45c-4ee5-79460d72b936',evaluation=True,isolate_cuda=True,port=1,demo_replay=r,max_existing_gpu_mib=1024,max_existing_gpu_utilization=0))
    sys.exit(rc)
