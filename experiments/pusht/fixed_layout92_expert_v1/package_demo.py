"""Package a successful fixed92 expert episode in a new directory."""
import io, json, os, sys
from argparse import ArgumentParser
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / 'fixed_layout92_act_v1'))
from fixed92_paths import ROBODOJO, ROOT as repo, digest

parser = ArgumentParser(description=__doc__)
parser.add_argument('run', type=Path, help='completed expert run from reconstruct.py')
parser.add_argument('--output', type=Path, default=repo/'data/pusht/fixed_layout92_expert_v1')
args = parser.parse_args()
run = args.run.resolve()
folder = args.output.resolve()
if folder.exists() or args.output.is_symlink():
    raise FileExistsError(args.output)

import h5py
import numpy as np
from PIL import Image
sys.path[:0]=[str(repo/'src'), str(ROBODOJO)]
from XPolicyLab.utils.process_data import _insert_rgb_marker,decode_image_bit
from mlpj.pusht.act_data import load_joint_episodes,load_rgb_observation
from mlpj.pusht.coverage import CoverageTracker,target_coverage
r=json.loads((run/'replay/result.json').read_text())
assert r['ok'] and r['native_task_success'] and r['coverage_sustained_success'] and r['coverage_final']>=.80
s=r['steps'];n=len(s);assert 0<n<=600 and all(row['completed'] and row['physical_steps']==10 for row in s)
tracker=CoverageTracker(r['initial']['objects']['t'][2])
for row in s:
    o=row['after']['objects'];tracker.observe(row['action_index'],o['t'],o['target_t'])
assert tracker.summary(r['coverage_initial'])['coverage_sustained_success']
protocol=json.loads((run/'replay/protocol.json').read_text())
folder.mkdir(parents=True,exist_ok=False)
dst=folder/'episode_0000000.hdf5'
tmp=folder/'episode_0000000.partial.hdf5'
with h5py.File(run/'paired.hdf5') as f,h5py.File(tmp,'x') as g:
    assert f.attrs['observations_recorded']==n
    g['instruction']='Push the T-shaped block to align it precisely with the gray T-shaped pad.'
    g['additional_info/frequency']=25
    g.attrs['provenance']='Reconstructed episode 92 layout; state-feedback scripted expert, fixed-layout training only.'
    g.attrs['layout_sha256']=protocol['layout_sha256']
    for group,field in [('action','action'),('state','sent_state')]:
        for key in f[group]:
            v=f[group+'/'+key][:n]
            ref=np.array([row[field][key[:-1]] for row in s]).reshape(v.shape)
            assert np.array_equal(v,ref)
            g[group+'/'+key]=v
    for cam in f['vision']:
        buffers=[]
        for bits in f['vision/'+cam+'/colors'][:n]:
            raw=bits.tobytes();rgb=np.asarray(Image.open(io.BytesIO(raw)))
            assert rgb.shape==(480,640,3)
            buf=_insert_rgb_marker(raw);decoded=decode_image_bit(buf)
            assert np.abs(decoded.astype(float)-rgb).mean()<.25
            buffers.append(buf)
        g['vision/'+cam+'/colors']=np.array(buffers,dtype='S')
        g['vision/'+cam+'/shape']=[480,640,3]
    for label in ('t','target_t'):
        g['diagnostics/'+label+'_after']=np.array([x['after']['objects'][label] for x in s])
    g['diagnostics/coverage_after']=[x['coverage']['coverage'] for x in s]
os.rename(tmp,dst)
states,actions=load_joint_episodes(folder,[0])[0];assert states.shape==actions.shape==(n,14)
for t in [0,n//2,n-1]:assert load_rgb_observation(dst,t).shape==(3,3,480,640)
source_run = run.relative_to(repo) if run.is_relative_to(repo) else run
sources = [run/'driver.py', run/'reconstruct.py', run/'replay/client_source.py']
if (run/'fixed92_paths.py').is_file():
    sources.append(run/'fixed92_paths.py')
manifest={'source_run':str(source_run),'policy':'scripted simulation-state feedback','episode_sha256':digest(dst),'frames':n,'valid_images':3*n,'frequency_hz':25,'layout_sha256':protocol['layout_sha256'],'source_code_sha256':{p.name:digest(p) for p in sources},'episode_file':dst.name,**{k:r[k] for k in ['coverage_initial','coverage_final','coverage_max','coverage_first_sustained_action','native_first_success_action','native_task_success']}}
(folder/'manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest))
