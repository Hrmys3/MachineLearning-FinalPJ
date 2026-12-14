"""Check frozen layout/model bindings, audit executed targets and summarize paired rollouts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(run, official, model):
    cfg=read(run/'client/protocol.json')
    server=read(run/'server/protocol.json')
    client=read(run/'client/result.json')
    sr=read(run/'server/result.json')
    layout=official/f"Assets/Eval_Layout/RoboDojo/arx_x5/0/push_T_{cfg['layout']}.json"
    assert (cfg['layout'] in range(10) or (cfg.get('extended_diagnostic') and cfg['layout'] in range(30,55))) and cfg['layout_sha256']==digest(layout)
    assert server['local_head']['head_sha256']==digest(model)
    assert cfg['server_protocol_sha256']==digest(run/'server/protocol.json')
    assert sr['ok'] and client['ok'] and client['video_returncode']==0
    probe = cfg.get('first_push_probe',False)
    assert probe == server.get('first_push_probe',False) and (not probe or cfg['layout']==5)
    assert server['execution_horizon']==1 and cfg['actions'] in ((200,) if probe else (1000, 1500) if cfg.get('extended_diagnostic') else (600,))
    if probe or cfg.get('extended_diagnostic'):
        assert client['simulator_timeout_actions']==server['max_actions']==cfg['actions']
    assert server['target_overlap_weights_newest_first']==[.6,.3,.1]
    rows=client['steps']
    actions=[json.loads(s) for s in (run/'server/action_events.jsonl').read_text().splitlines()]
    assert len(actions)==len(rows)==len(sr['forward_events'])==client['completed_actions']
    keys=['left_arm_joint_state','left_ee_joint_state','right_arm_joint_state','right_ee_joint_state']
    xy=np.array([r['after']['objects']['t'][:2] for r in rows])
    initial=np.array(client['initial']['objects']['t'][:2])
    pad=np.array(client['initial']['objects']['target_t'][:2])
    displacement=np.linalg.norm(xy-initial,axis=1)
    motion=np.flatnonzero(displacement>.003)
    speed=25*np.linalg.norm(np.diff(np.vstack([initial,xy]),axis=0),axis=1)
    error=0.;chunks=[]
    for i,(row,event) in enumerate(zip(rows,actions),1):
        assert row['action_index']==event['request_index']==i and event['actual_forwards_this_request']==1
        assert row['action']==event['actions'][0]
        chunks=[event['components']['fused_chunk_prefix'],*chunks][:3]
        mean=np.average([x[k] for k,x in enumerate(chunks)],axis=0,weights=[.6,.3,.1][:len(chunks)])
        error=max(error,np.abs(mean-np.concatenate([row['action'][k] for k in keys])).max())
    assert error<1e-6
    return dict(run=str(run),layout=cfg['layout'],layout_sha256=cfg['layout_sha256'],head_sha256=digest(model),
                steps=len(rows),native=client['native_task_success'],sustained=client['coverage_sustained_success'],
                first_sustained=client['coverage_first_sustained_action'],first_motion=int(motion[0])+1 if len(motion) else None,
                max_coverage=client['coverage_max'],final_coverage=client['coverage_final'],initial_distance_mm=1000*np.linalg.norm(initial-pad),
                final_distance_mm=1000*np.linalg.norm(xy[-1]-pad),closest_mm=1000*np.linalg.norm(xy-pad,axis=1).min(),
                peak_speed_mps=speed.max(),max_applied_error=float(error),failure=client.get('failure_reason'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--official-root',type=Path,required=True)
    parser.add_argument('--head',type=Path,required=True)
    args=parser.parse_args()
    result=verify(args.run,args.official_root,args.head)
    data=json.dumps(result,indent=2)
    (args.run/'verified.json').write_text(data+'\n');print(data)
