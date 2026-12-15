"""Trace the released official contact windows back to arms and time intervals, on CPU."""
import argparse
from collections import Counter
import os
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.spatial.transform import Rotation

CACHE = Path("outputs/pusht/checks/multilayout_v1/train_contacts")
DATA = Path("data/pusht/robodojo_demos/1127bda94f17/data/RoboDojo/push_T/arx_x5/data")
MODEL = Path("outputs/pusht/train/multilayout_diverse_v1")
EXPERT = Path("outputs/pusht/checks/push92_expert_aujnbr8m")
MIRROR = [1,-1,1,-1,1,-1,1,1,1,-1,-1]


def provenance(f, rows):
    # The opening, height and unsigned angle between jaw and travel survive the
    # world-to-object rotation and jaw sign convention in the release extractor.
    candidates = []
    for arm in ("left", "right"):
        pose = f[f"state/{arm}_ee_poses"][:]
        rot = Rotation.from_quat(np.roll(pose[:,3:], -1, axis=1)).as_matrix()
        tip = pose[:,:3] + .15757*rot[:,:,0]
        grip = f[f"action/{arm}_ee_joint_states"][:,0]
        for dt in (8,16):
            for t in range(0,len(tip)-dt,4):
                delta = tip[t+dt,:2]-tip[t,:2]
                length = np.linalg.norm(delta)
                if .007 < length < .11:
                    jaw = rot[t,:2,1]
                    angle = abs(jaw @ delta)/(np.linalg.norm(jaw)*length)
                    candidates.append(((arm,t,t+dt), [tip[t,2],grip[t],angle]))
    keys = np.array([v for _,v in candidates]).reshape(-1,3)
    ids = []
    for row in rows:
        values = [row[6],row[7],abs(row[2:4] @ row[4:6])]
        matches = np.where(np.max(np.abs(keys-values),axis=1)<1e-9)[0]
        if len(matches) != 1:
            raise ValueError(f"Ambiguous interval in {f.filename}: {matches}")
        ids.append(candidates[matches[0]][0])
    return ids


def merge_events(intervals):
    events = []
    for arm, t, end in sorted(intervals):
        if events and events[-1][0]==arm and t <= events[-1][2]:
            events[-1][2]=max(events[-1][2],end)
        else:
            events.append([arm,t,end])
    return events


def teacher_pair_count(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    objects = [r["before"]["objects"] for r in rows if r["completed"]]
    block = np.array([obj["t"] for obj in objects])
    pad = np.array([obj["target_t"][:2] for obj in objects])
    angles = Rotation.from_quat(np.roll(block[:,3:], -1, axis=1)).as_matrix()
    yaws = np.arctan2(angles[:,1,0], angles[:,0,0])
    error = pad - block[:,:2]
    norms = np.linalg.norm(error,axis=1)
    count = 0
    for i in np.flatnonzero((norms >= .002) & (norms <= .010)):
        dyaw = yaws-yaws[i]
        mask = ((np.arange(len(norms)) > i) & (norms >= .002) & (norms <= .010) &
                (np.linalg.norm(block[:,:2]-block[i,:2],axis=1) <= .010) &
                (error @ error[i] < -.8*norms*norms[i]) &
                (abs(np.arctan2(np.sin(dyaw),np.cos(dyaw))) < np.deg2rad(5)))
        count += int(mask.sum())
    print("teacher frames",len(objects),"opposite terminal correction candidates",count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA, help="官方 train50 示范目录")
    parser.add_argument("--cache", type=Path, default=CACHE, help="接触窗口缓存目录")
    parser.add_argument("--model-dir", type=Path, default=MODEL, help="包含 report.json 和 head.npz 的目录")
    parser.add_argument("--expert-run", type=Path, default=Path(os.getenv("PUSHT_FIXED92_EXPERT_RUN") or EXPERT),
                        help="含 replay/step_events.jsonl 的专家运行目录，默认沿用 PUSHT_FIXED92_EXPERT_RUN")
    args = parser.parse_args()
    expert_events = args.expert_run.expanduser() / "replay/step_events.jsonl"
    ids = json.loads(Path("configs/pusht/splits_v1.json").read_text())["train50"]
    for path in (args.model_dir / "report.json", args.model_dir / "head.npz", expert_events):
        if not path.is_file():
            parser.error(f"缺少接触审计输入 {path}")
    report = json.loads((args.model_dir / "report.json").read_text())
    if ids != report["train_episode_ids"]:
        parser.error("模板使用的示范与 train50 不一致")
    if report.get("expert_events_sha256") and hashlib.sha256(expert_events.read_bytes()).hexdigest() != report["expert_events_sha256"]:
        parser.error("专家轨迹与模板报告的 SHA256 不一致")
    all_rows, metadata = [], []
    for episode in ids:
        name = f"episode_{episode:07d}"
        cache = args.cache/(name+".npy")
        assert hashlib.sha256(cache.read_bytes()).hexdigest() == report["cache_hashes"][name]
        raw = np.load(cache)
        rows = raw[(np.linalg.norm(raw[:,8:10],axis=1)<2.2) & (abs(raw[:,10])<48)]
        with h5py.File(args.data/(name+".hdf5")) as f:
            intervals = provenance(f, rows)
        events = merge_events(intervals)
        print("episode",episode,"windows",len(rows),"interval groups",len(events))
        event_counts = Counter()
        for arm,t,end in intervals:
            event = next(i for i,(a,s,e) in enumerate(events) if a==arm and s<=t and end<=e)
            metadata.append((episode,event))
            event_counts[event] += 1
        print("  spans (arm,start,end,window count)", [(*span,event_counts[i]) for i, span in enumerate(events)])
        all_rows.extend(rows)
    print("total",len(all_rows),"episode-event groups",len(set(metadata)))
    real = np.array(all_rows)
    aug = np.concatenate((real,real*MIRROR))
    desc = aug[:,:8]*[40,40,1,1,.5,.5,4,.5]
    _, labels = kmeans2(desc,32,minit="++",seed=0,iter=30)
    with np.load(args.model_dir / "head.npz") as f:
        bank = f["push_bank"]
    for label in np.unique(labels):
        idx = np.flatnonzero(labels==label)
        if len(idx)<3:
            continue
        median = np.median(aug[idx],axis=0)
        for j in (2,4):
            median[j:j+2] /= max(.01,np.linalg.norm(median[j:j+2]))
        matched = np.flatnonzero(np.all(np.isclose(bank,median,rtol=0,atol=1e-10),axis=1))
        assert len(matched)==1
        sources = [metadata[i%len(real)] for i in idx]
        episode_counts = Counter(ep for ep,_ in sources)
        ep, count = episode_counts.most_common(1)[0]
        kept = [i for i, (e,_) in zip(idx,sources) if e!=ep]
        angle = None
        if kept:
            response = np.median(aug[kept,8:10],axis=0)
            u, v = median[8:10],response
            angle = round(float(np.rad2deg(np.arctan2(abs(u[0]*v[1]-u[1]*v[0]),u@v))),2)
        print("mode",matched.item(),"real",int(sum(idx<len(real))),"all",len(idx),
              "episodes",len(episode_counts),"interval groups",len(set(sources)),
              "largest",ep,count,"angle after omission (deg)",angle)
    teacher_pair_count(expert_events)


if __name__=="__main__":
    main()
