"""Real-data ACT readiness: parity, batch64, small fit, exact resume, env boundaries."""
import argparse
from mlpj.pusht.pusht2d.bootstrap import prepare


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/pusht/pusht2d/diagnostic_v1.json')
    p.add_argument('--output',required=True)
    a=p.parse_args();out=prepare(a.output)
    try:run(a,out)
    except Exception:
        import traceback
        (out/'error.txt').write_text(traceback.format_exc())
        raise


def run(args,out):
    import copy
    import gc
    import json
    import time
    import numpy as np
    import torch
    from mlpj.pusht.pusht2d.data import SplitData,read_json,write_json,sha256
    from mlpj.pusht.pusht2d.runtime import (configure,make_model,optimizer_for,freeze,step,
        validate,save_checkpoint,restore)
    cfg=read_json(args.config);configure(cfg['seed']);started=time.monotonic()
    data=SplitData(cfg,'train');valid=SplitData(cfg,'validation');freeze(out,cfg,data)
    assert len(data)==20482 and len(valid)==2668
    # Verify cache semantics against the actual reader, on both train and validation.
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    pin=read_json(cfg['dataset'])
    native=LeRobotDataset(pin['repo_id'],root=pin['local_dir'],revision=pin['revision'],
        delta_timestamps={'action':[i/10 for i in range(cfg['chunk_size'])]},video_backend='torchcodec')
    checks=0
    for source in (data,valid):
        for eid in source.ids[:2]:
            starts=int(native.episode_data_index['from'][eid])
            for t in (0,len(source.episodes[eid][2])-1):
                idx=source.table.index((eid,t));batch=source.batch([idx],device='cpu');item=native[starts+t]
                for key in ('observation.state','action','action_is_pad'):
                    assert torch.equal(batch[key][0],item[key]),(eid,t,key)
                torch.testing.assert_close(batch['observation.image'][0],item['observation.image'],atol=1/255,rtol=0)
                checks+=1
    del native
    # The actual normalization module receives only train statistics.
    model=make_model(cfg,data.stats);optimizer=optimizer_for(model,cfg)
    sample=data.batch([0,len(data)//2])
    normalized=model.normalize_inputs(sample)
    for key in ('observation.state','observation.image'):
        expected=(sample[key]-data.stats[key]['mean'].cuda())/(data.stats[key]['std'].cuda()+1e-8)
        torch.testing.assert_close(normalized[key],expected)
    # One complete batch64 update includes optimizer state allocation in the peak.
    torch.cuda.reset_peak_memory_stats()
    batch=data.batch(np.random.default_rng(4).integers(len(data),size=cfg['batch_size']))
    t=time.monotonic();metrics=step(model,optimizer,batch,cfg['gradient_clip_norm']);torch.cuda.synchronize()
    capacity={'batch_size':cfg['batch_size'],'metrics':metrics,'elapsed_s':time.monotonic()-t,
              'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
              'peak_reserved_mib':torch.cuda.max_memory_reserved()/2**20}
    write_json(out/'capacity.json',capacity);print('batch64 capacity passed',flush=True)
    del model,optimizer,batch,sample,normalized,expected;gc.collect();torch.cuda.empty_cache()
    # Isolated fixed small batch, same model/config; this is not a candidate model.
    configure(cfg['seed']);model=make_model(cfg,data.stats);optimizer=optimizer_for(model,cfg)
    indices=[0,10,20,30];batch=data.batch(indices)
    before=validate(model,data,indices,4)
    with (out/'overfit.jsonl').open('x') as log:
        for update in range(1,101):
            row=step(model,optimizer,batch,cfg['gradient_clip_norm'])
            log.write(json.dumps({'update':update,**row})+'\n');log.flush()
            if update%25==0:print(f'overfit {update}: loss={row["loss"]:.6f}',flush=True)
    after=validate(model,data,indices,4)
    overfit={'updates':100,'positions':[data.table[i] for i in indices],'before':before,'after':after,
             'passed':after['prior_valid_l1'] < before['prior_valid_l1']*0.8}
    write_json(out/'overfit_result.json',overfit)
    assert overfit['passed'], 'Small-batch prior L1 did not improve enough; inspect before training'
    del model,optimizer,batch;gc.collect();torch.cuda.empty_cache()
    # Continuous4 versus saved2 + restored2, checking optimizer, RNG and samples too.
    configure(cfg['seed']);model=make_model(cfg,data.stats);optimizer=optimizer_for(model,cfg)
    sampler=np.random.default_rng(cfg['seed']);trajectory=[]
    for update in range(1,5):
        ix=sampler.integers(len(data),size=4)
        metrics=step(model,optimizer,data.batch(ix),cfg['gradient_clip_norm'])
        trajectory.append((ix.tolist(),metrics))
        if update==2:save_checkpoint(out/'resume_at_2.pt',model,optimizer,sampler,update,cfg)
    reference={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    ref_optimizer=copy.deepcopy(optimizer.state_dict())
    ref_rng=torch.get_rng_state().clone();ref_cuda=[s.clone() for s in torch.cuda.get_rng_state_all()]
    ref_sampler=copy.deepcopy(sampler.bit_generator.state)
    obs={k:v for k,v in data.batch([0]).items() if k.startswith('observation.')}
    prediction=model.predict_action_chunk(obs).cpu()
    del model,optimizer;gc.collect();torch.cuda.empty_cache()
    model=make_model(cfg,data.stats,initialize=False);optimizer=optimizer_for(model,cfg)
    update,_=restore(out/'resume_at_2.pt',model,optimizer,sampler,cfg);assert update==2
    replay=[]
    for update in range(3,5):
        ix=sampler.integers(len(data),size=4)
        replay.append((ix.tolist(),step(model,optimizer,data.batch(ix),cfg['gradient_clip_norm'])))
    assert replay==trajectory[2:], (replay,trajectory[2:])
    max_diff=max(float((v.cpu()-reference[k]).abs().max()) for k,v in model.state_dict().items())
    assert max_diff==0
    def equal(a,b):
        if isinstance(a,torch.Tensor):return torch.equal(a.cpu(),b.cpu())
        if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
        if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
        return a==b
    assert equal(ref_optimizer,optimizer.state_dict())
    assert torch.equal(ref_rng,torch.get_rng_state())
    assert equal(ref_cuda,torch.cuda.get_rng_state_all()) and ref_sampler==sampler.bit_generator.state
    assert torch.equal(prediction,model.predict_action_chunk(obs).cpu())
    model.reset();chunk=model.predict_action_chunk(obs)
    for i in range(cfg['execution_steps']):torch.testing.assert_close(model.select_action(obs),chunk[:,i],atol=0,rtol=0)
    assert len(model._action_queue)==0
    model.reset();assert len(model._action_queue)==0
    # Reject mismatched config, do not silently resume a different experiment.
    bad=copy.deepcopy(cfg);bad['seed']+=1
    try:restore(out/'resume_at_2.pt',model,optimizer,sampler,bad)
    except AssertionError:pass
    else:raise AssertionError('Changed resume configuration accepted')
    resume={'continuous_updates':4,'split_updates':[2,2],'batch_size':4,'parameter_max_abs_diff':max_diff,
            'losses_samples_optimizer_rng_equal':True,'reloaded_prediction_equal':True,
            'queue_execution_steps':cfg['execution_steps'],'checkpoint_sha256':sha256(out/'resume_at_2.pt')}
    write_json(out/'resume_result.json',resume)
    import gymnasium as gym
    import gym_pusht  # noqa: F401
    env=gym.make('gym_pusht/PushT-v0',obs_type='pixels_agent_pos',render_mode='rgb_array')
    obs,_=env.reset(seed=800000);assert env.spec.max_episode_steps==300
    # Actual physical success: move block to goal pose in a dedicated diagnostic setup.
    body=env.unwrapped.block;goal=env.unwrapped.goal_pose
    body.angle=float(goal[2]);body.position=tuple(goal[:2]);body.velocity=(0,0);body.angular_velocity=0
    env.unwrapped.space.reindex_shapes_for_body(body)
    _,reward,term,trunc,info=env.step(obs['agent_pos'])
    assert term and info['is_success'] and info['coverage']>0.95 and reward==1
    physical_success=info['coverage']
    # Boundary contract: mock only coverage, not counted as physical policy success.
    for coverage,expected in [(0.95,False),(0.950001,True)]:
        obs,_=env.reset(seed=800000)
        env.unwrapped._get_coverage=lambda value=coverage:value
        _,reward,term,_,info=env.step(obs['agent_pos'])
        assert term==expected and info['is_success']==expected
    env.close()
    env=gym.make('gym_pusht/PushT-v0',obs_type='pixels_agent_pos',render_mode='rgb_array')
    obs,_=env.reset(seed=800000);hold=obs['agent_pos'].copy()
    for i in range(300):
        _,_,term,trunc,_=env.step(hold)
        assert not term and trunc==(i==299)
    env.close()
    boundaries={'physical_goal_setup_coverage':float(physical_success),'strict_threshold_mock_passed':True,
                'native_timeout_step':300,'not_policy_success':True}
    write_json(out/'environment_boundaries.json',boundaries)
    write_json(out/'result.json',{'status':'passed','reader_parity_checks':checks,'capacity':capacity,
        'overfit':overfit,'resume':resume,'environment_boundaries':boundaries,'elapsed_s':time.monotonic()-started})
    print('All readiness diagnostics passed',flush=True)


if __name__=='__main__':main()
