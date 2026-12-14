"""Fit object-frame local push models from train-only demonstrations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import cv2
import h5py
import numpy as np
from scipy.cluster.vq import kmeans2

from fixed92_paths import EXPERT_RUN, ROBODOJO, digest
from table_pose import CAMS, TablePose, rot2, wrist_frame, wrap

sys.path.insert(0, str(ROBODOJO))


def calibration(f):
    cams=[f[f'vision/{key}/extrinsic_matrix'][0] for key in CAMS]
    wrist=[np.linalg.inv(wrist_frame(f[f'state/{side}_ee_poses'][0]))@e for side,e in zip(('left','right'),cams[1:])]
    return dict(cam_k=np.array([f[f'vision/{key}/intrinsic_matrix'][:] for key in CAMS]),
                head_camera=cams[0],wrist_cal=np.array(wrist))


def pose3(p):
    m=wrist_frame(p)
    return np.r_[m[:2,3],np.arctan2(m[1,0],m[0,0])]


def contact(block,end,ee,ee_end,grip):
    local=rot2(-block[2]); w=wrist_frame(ee); b=wrist_frame(ee_end)
    tip=w[:3,3]+w[:3,0]*.15757
    last=b[:3,3]+b[:3,0]*.15757
    d=local@(last[:2]-tip[:2]); length=np.linalg.norm(d)
    effect=local@(end[:2]-block[:2])
    anchor=local@(tip[:2]-block[:2])
    if (not .007<length<.11 or not .006<np.linalg.norm(effect)<.14 or
            np.linalg.norm(anchor)>.081 or max(tip[2],last[2])>.786 or min(tip[2],last[2])<.755
            or w[2,0]>-.83 or effect@d<=0):
        return None
    jaw=local@w[:2,1];jaw/=np.linalg.norm(jaw)
    if jaw[0]<0:jaw=-jaw
    return np.r_[anchor,d/length,jaw,tip[2],grip,effect/length,wrap(end[2]-block[2])/length]


def official(path):
    from XPolicyLab.utils.process_data import decode_image_bit
    cv2.setNumThreads(1)
    with h5py.File(path) as f:
        v=TablePose(calibration(f))
        eff=[f[f'state/{side}_ee_poses'][:] for side in ['left','right']]
        grip=[f[f'action/{side}_ee_joint_states'][:,0] for side in ['left','right']]
        poses={}
        prev=None
        for t in range(0,len(eff[0]),4):
            ee=[arm[t] for arm in eff]
            near=any((e[:3]+wrist_frame(e)[:3,0]*.15757)[2]<.79 for e in ee)
            if not near:continue
            images={k:decode_image_bit(f[f'vision/{k}/colors'][t]) for k in CAMS}
            state,score=v.detect(images,ee,'block',prev)
            if score>=.58:poses[t]=state;prev=state
        rows=[]
        for t,state in poses.items():
            for dt in (8,16):
                if t+dt not in poses:continue
                for arm,g in zip(eff,grip):
                    row=contact(state,poses[t+dt],arm[t],arm[t+dt],g[t])
                    if row is not None: rows.append(row)
        return np.asarray(rows).reshape(-1,11)


def expert(path):
    rows=[x for line in path.open() if (x:=json.loads(line))['completed']]
    result=[]
    for i in range(0,len(rows)-10,2):
        r,b=rows[i],rows[i+10]
        row=contact(pose3(r['before']['objects']['t']),pose3(b['before']['objects']['t']),
                    r['sent_state']['left_ee_pose'],b['sent_state']['left_ee_pose'],r['action']['left_ee_joint_state'][0])
        if row is not None:result.append(row)
    return np.array(result)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--mode',choices=['cache','paired','diverse','feedback'],required=True)
    args=p.parse_args()
    ids=json.loads(Path('configs/pusht/splits_v1.json').read_text())['train50']
    paths=[args.data/f'episode_{i:07d}.hdf5' for i in ids]
    if args.mode=='cache':
        args.cache.mkdir(parents=True,exist_ok=True)
        missing=[p for p in paths if not (args.cache/(p.stem+'.npy')).exists()]
        with ProcessPoolExecutor(6) as pool:
            for path,result in zip(missing,pool.map(official,missing)):
                with (args.cache/(path.stem+'.npy')).open('xb') as stream:
                    np.save(stream, result)
                print(path.stem,len(result),flush=True)
        return
    base=Path('outputs/pusht/train/fixed92_local_visual_v1')
    with np.load(base/'head.npz') as z:model=dict(z)
    with h5py.File(paths[0]) as f:model.update(calibration(f))
    ref=EXPERT_RUN/'replay/step_events.jsonl'
    x=expert(ref); groups=[x]
    diverse=args.mode!='paired'
    if diverse:
        data=np.concatenate([np.load(args.cache/(p.stem+'.npy')) for p in paths])
        # Clip implausible OCR pose jumps prior to fitting contact response.
        data=data[(np.linalg.norm(data[:,8:10],axis=1)<2.2)&(abs(data[:,10])<48)]
        groups.append(data)
    bank=[]; counts=[]
    for i,rows in enumerate(groups):
        mirrored=rows*np.array([1,-1,1,-1,1,-1,1,1,1,-1,-1]);rows=np.concatenate([rows,mirrored])
        desc=rows[:,:8]*[40,40,1,1,.5,.5,4,.5]
        _,labels=kmeans2(desc, 4 if i==0 else min(32,len(desc)), minit='++',seed=0,iter=30)
        for label in np.unique(labels):
            cluster=rows[labels==label]
            if len(cluster)<3:continue
            mode=np.median(cluster,axis=0)
            for j in [2,4]:mode[j:j+2]/=max(.01,np.linalg.norm(mode[j:j+2]))
            bank.append(mode);counts.append(len(cluster))
    if args.mode=='feedback':
        from contact_feedback import fit_mobility, boundary_bank
        coef,height,n=fit_mobility(data)
        model.update(mobility=coef,mobility_samples=n)
        generated=boundary_bank(coef,height)
        bank=list(bank[:3])+list(generated)
        counts=counts[:3]+[0]*len(generated)
    model.update(push_bank=np.array(bank),push_counts=np.array(counts),skill_mode=args.mode)
    args.output.mkdir(parents=True,exist_ok=False)
    dest=args.output/'head.npz';np.savez(dest,**model)
    report=json.loads((base/'report.json').read_text())
    report.update(parent_sha256=report['head_sha256'],head_sha256=digest(dest),skill_mode=args.mode,
                  numeric_sample_counts=[len(g) for g in groups],train_episode_ids=ids if diverse else [],
                  expert_events_sha256=digest(ref),cache_hashes={p.stem:digest(args.cache/(p.stem+'.npy')) for p in paths} if diverse else {},
                  trainer_sha256=digest(Path(__file__)),contact_modes=len(bank))
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(report['numeric_sample_counts'],len(bank))
if __name__=='__main__':main()
