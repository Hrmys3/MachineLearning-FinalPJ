"""Fit a local linear Cartesian retargeting head from counterfactual expert targets."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from local_head import basis, features, vision
from tip_xy import TipXYLimit
from visual_retarget import VisualRetarget, wrist_frame

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--base',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args = parser.parse_args()
root=Path.cwd()
up=Path('/home/catlab/ml-ws/MachineLearning-FinalPJ/third_party/pusht/RoboDojo')
sys.path.insert(0,str(up))
from XPolicyLab.utils.process_data import decode_image_bit

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

with np.load(args.base/'head.npz') as f: model=dict(f)
report=json.loads((args.base/'report.json').read_text())
assert model['state_anchor']==0 and report['head_sha256']==digest(args.base/'head.npz')
source=next((up.parents[2]/'data/pusht/robodojo_demos').glob('*/data/RoboDojo/push_T/arx_x5/data/episode_0000092.hdf5'))
with h5py.File(source) as f:
    keys=('cam_head','cam_left_wrist')
    model['intrinsics']=np.stack([f[f'vision/{k}/intrinsic_matrix'][:] for k in keys])
    model['head_camera']=f['vision/cam_head/extrinsic_matrix'][0]
    model['wrist_camera']=np.linalg.inv(wrist_frame(f['state/left_ee_poses'][0]))@f['vision/cam_left_wrist/extrinsic_matrix'][0]
    for t in [10,100,200]:
        np.testing.assert_allclose(wrist_frame(f['state/left_ee_poses'][t])@model['wrist_camera'],
                                   f['vision/cam_left_wrist/extrinsic_matrix'][t],atol=1e-5)
expert=root/'outputs/pusht/checks/push92_expert_aujnbr8m'
rows=[r for line in (expert/'replay/step_events.jsonl').open() if (r:=json.loads(line))['completed']]
objects=np.array([r['before']['objects']['t'][:2] for r in rows])
moving=np.flatnonzero(np.linalg.norm(np.diff(objects,axis=0),axis=1)>.0004)
strokes=np.split(moving,np.flatnonzero(np.diff(moving)>6)+1)
assert len(strokes)==3
windows=[]; refs=[]; n=len(rows)
jac_targets=np.zeros((n,3,6,3))
arm=TipXYLimit(expert/'upstream/Assets/Robots/x5/X5A.urdf',.05)
q0=rows[0]['sent_state']; rot0=arm.fk(q0['left_arm_joint_state'])[1]
world=wrist_frame(q0['left_ee_pose'])[:3,:3]@rot0.T
position=np.array(q0['left_ee_pose'][:3])-world@arm.fk(q0['left_arm_joint_state'])[0]
demo=root/'data/pusht/fixed_layout92_expert_v1/episode_0000000.hdf5'
assert digest(demo)==report['demo_sha256']
with np.load(root/'outputs/pusht/checks/fixed92_fusion_offline_v1/predictions.npz') as z:
    q,target=z['state'],z['target']
    chunk=.75*z['absolute'][:,:3]+.25*z['residual'][:,:3]
with h5py.File(demo) as f:
    def rgb(t):return {k:decode_image_bit(f[f'vision/{k}/colors'][t]) for k in keys}
    design=np.stack([basis(np.r_[features(q[t],chunk[t],vision(rgb(t))),t/model['phase_scale']],
                           model['centers'],model['bandwidth']) for t in range(n)])
    observer=VisualRetarget(model)
    for previous,current in zip(strokes,strokes[1:]):
        # Estimate the next contact pose while the hand is lifted between expert pushes.
        start=previous[-1]+4;freeze=(start+current[0])//2;end=current[-1]+10
        windows.append([start,freeze,end])
        measurements=[]
        for t in range(start,freeze+1,3):
            pose,score=observer.estimate(rgb(t),rows[t]['sent_state']['left_ee_pose'])
            if score>=.5: measurements.append(pose)
        assert len(measurements)>=3
        ref=np.median(measurements,axis=0);refs.append(ref)
        direction=objects[current[-1]+1]-objects[current[0]]
        direction/=np.linalg.norm(direction)
        for t in range(start,end+1):
            for k in range(3):
                j=min(t+k,n-1)
                pos,rot,origins,axes=arm.fk(target[j,:6])
                tip=pos+rot@np.array([.15757,0,0])
                jac=np.vstack((world@np.cross(axes,tip-origins).T,.18*world@np.asarray(axes).T))
                # Counterfactual labels: shift/rotate the contact relative to the displaced T.
                # Fade longitudinal displacement along the stroke to retain the nominal endpoint.
                progress=np.clip((j-current[0])/max(1,current[-1]-current[0]),0,1)
                gain=min(1,(j-start+1)/8,(end-j+1)/8)
                delta=np.zeros((6,3));delta[:2,:2]=np.eye(2)-progress*np.outer(direction,direction)
                radius=(world@tip+position)[:2]-objects[j]
                delta[:2,2]=[-radius[1],radius[0]];delta[5,2]=.18
                jac_targets[t,k]=max(0,gain)*jac.T@np.linalg.solve(jac@jac.T+1e-5*np.eye(6),delta)
# A symmetric infinitesimal displacement along each independent axis gives the three slope labels.
weights=np.linalg.solve(design.T@design+.002*np.eye(design.shape[1]),design.T@jac_targets.reshape(n,-1))
model.update(retarget_weights=weights.reshape(-1,3,6,3),windows=np.array(windows),reference_pose=np.array(refs))
args.output.mkdir(parents=True,exist_ok=False)
path=args.output/'head.npz';np.savez(path,**model)
report.update(parent_sha256=report['head_sha256'],head_sha256=digest(path),calibration_sha256=digest(source),
              windows=model['windows'].tolist(),reference_pose=model['reference_pose'].tolist(),
              retarget_source={p.name:digest(p) for p in [Path(__file__),Path(__file__).with_name('visual_retarget.py')]})
(args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
print(report['windows'],report['reference_pose'])
