"""Native LeRobot ACT training, reproducible continuation, and bounded evaluation."""
import copy
import hashlib
import importlib.metadata
import os
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.act.modeling_act import ACTPolicy

from .data import SplitData, read_json, write_json, sha256


def configure(seed):
    torch.set_num_threads(2)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def model_config(cfg):
    assert cfg['scheduler'] is None and cfg['amp'] is False and cfg['deterministic'] is True
    assert cfg['action_clipping'] == [0,512] and cfg['max_episode_steps'] == 300
    return PreTrainedConfig.from_pretrained(Path(cfg['policy_config']).parent)


def make_model(cfg, stats, initialize=True):
    policy_cfg = model_config(cfg)
    assert policy_cfg.chunk_size == cfg['chunk_size'] and policy_cfg.n_action_steps == cfg['execution_steps']
    if not initialize:
        policy_cfg.pretrained_backbone_weights = None
    else:
        weights = Path(torch.hub.get_dir())/'checkpoints'/cfg['backbone_file']
        assert weights.exists() and sha256(weights) == cfg['backbone_sha256'], 'Pinned local ImageNet weights required'
    model = ACTPolicy(policy_cfg, dataset_stats=stats).cuda()
    # Only controls initialization, keep the frozen declared configuration after loading.
    model.config = model_config(cfg)
    return model


def optimizer_for(model, cfg):
    opt = cfg['optimizer']
    assert model.config.optimizer_lr == opt['lr']
    assert model.config.optimizer_weight_decay == opt['weight_decay']
    return torch.optim.AdamW(model.get_optim_params(), lr=opt['lr'], betas=tuple(opt['betas']),
        eps=opt['eps'], weight_decay=opt['weight_decay'], foreach=False, fused=False)


def signature(cfg):
    files = [cfg[k] for k in ('dataset','split','stats','policy_config','data_manifest')]
    files += [str(p) for p in sorted(Path('src/mlpj/pusht/pusht2d').glob('*.py'))]
    files += [str(p) for folder in ('train','eval','checks') for p in sorted(Path(f'scripts/pusht/{folder}/pusht2d').glob('*.py'))]
    import inspect
    import lerobot.policies.act.modeling_act as act
    import gym_pusht.envs.pusht as env
    files += [inspect.getfile(act),inspect.getfile(env)]
    payload = {'config':cfg, 'files':{p:sha256(p) for p in files},
               'versions':{p:importlib.metadata.version(p) for p in ('torch','torchvision','lerobot','gym-pusht','numpy','av')},
               'cuda':torch.version.cuda,'gpu_name':torch.cuda.get_device_name()}
    return payload


def freeze(out, cfg, data):
    import yaml
    (out/'parameters.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True))
    write_json(out/'provenance.json',signature(cfg))
    write_json(out/'data_files.json',data.hashes)
    (out/'source_commit.txt').write_text(subprocess.check_output(['git','rev-parse','HEAD'],text=True))
    # Keep source and exact inputs, not just hashes, for future diagnosis.
    files = list(sorted(Path('src/mlpj/pusht/pusht2d').glob('*.py')))
    files += [Path(cfg[k]) for k in ('dataset','split','stats','policy_config')]
    files += [p for folder in ('train','eval','checks') for p in sorted(Path(f'scripts/pusht/{folder}/pusht2d').glob('*.py'))]
    for path in files:
        dest=out/'source'/path
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(path.read_bytes())


def step(model, optimizer, batch, clip):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss, metrics = model(batch)
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite loss')
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),clip,error_if_nonfinite=True)
    optimizer.step()
    return {'loss':float(loss.detach()), **metrics,'gradient_norm':float(norm),
            'valid_fraction':float((~batch['action_is_pad']).float().mean())}


@torch.no_grad()
def validate(model, data, indices, batch_size):
    model.eval()
    total, elements = 0.,0
    for start in range(0,len(indices),batch_size):
        batch=data.batch(indices[start:start+batch_size])
        pred=model.predict_action_chunk({k:batch[k] for k in ('observation.image','observation.state')})
        std=data.stats['action']['std'].cuda()
        error=((pred-batch['action'])/std).abs()
        mask=(~batch['action_is_pad']).unsqueeze(-1).expand_as(error)
        total+=float(error[mask].sum())
        elements+=int(mask.sum())
    return {'prior_valid_l1':total/elements,'valid_elements':elements,'positions':len(indices)}


def save_checkpoint(path, model, optimizer, sampler, update, cfg, extra=None):
    state={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'sampler':sampler.bit_generator.state,
           'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),
           'cuda_rng':torch.cuda.get_rng_state_all(),'update':update,'signature':signature(cfg),'extra':extra or {}}
    tmp=Path(str(path)+'.tmp')
    torch.save(state,tmp)
    os.replace(tmp,path)


def restore(path, model, optimizer, sampler, cfg):
    # Trusted local checkpoints only; never load untrusted pickle files.
    state=torch.load(path,map_location='cpu',weights_only=False)
    assert state['signature']==signature(cfg), 'Resume config/code/dependency mismatch'
    model.load_state_dict(state['model'],strict=True)
    optimizer.load_state_dict(state['optimizer'])
    sampler.bit_generator.state=state['sampler']
    random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng'])
    torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
    return state['update'],state['extra']


def train(cfg, out, updates=None, resume=None):
    begin=time.monotonic()
    configure(cfg['seed'])
    train_data=SplitData(cfg,'train');valid_data=SplitData(cfg,'validation')
    freeze(out,cfg,train_data)
    model=make_model(cfg,train_data.stats,initialize=resume is None)
    optimizer=optimizer_for(model,cfg)
    sampler=np.random.default_rng(cfg['seed'])
    start,extra=(0,{'best_prior_valid_l1':None})
    if resume:
        start,extra=restore(resume,model,optimizer,sampler,cfg)
    target=cfg['updates'] if updates is None else updates
    if not start < target <= cfg['updates']:
        raise ValueError('Requested cumulative updates outside frozen budget')
    val_indices=valid_data.validation_indices()
    write_json(out/'validation_positions.json',[valid_data.table[i] for i in val_indices])
    initial=validate(model,valid_data,val_indices,cfg['validation_batch_size'])
    write_json(out/'initial_validation.json',initial)
    if extra.get('best_prior_valid_l1') is None:
        extra['best_prior_valid_l1']=initial['prior_valid_l1']
        save_checkpoint(out/'best.pt',model,optimizer,sampler,start,cfg,extra)
    elif resume:
        extra['inherited_best_source']=str(Path(resume).parent/'best.pt')
    with (out/'metrics.jsonl').open('x') as log:
        for update in range(start+1,target+1):
            indices=sampler.integers(len(train_data),size=cfg['batch_size'])
            metrics=step(model,optimizer,train_data.batch(indices),cfg['gradient_clip_norm'])
            row={'update':update,**metrics,'sample_positions':[train_data.table[i] for i in indices]}
            if update%cfg['validation_interval']==0 or update==target:
                row['validation']=validate(model,valid_data,val_indices,cfg['validation_batch_size'])
                if row['validation']['prior_valid_l1'] < extra['best_prior_valid_l1']:
                    extra['best_prior_valid_l1']=row['validation']['prior_valid_l1']
                    save_checkpoint(out/'best.pt',model,optimizer,sampler,update,cfg,extra)
            import json
            log.write(json.dumps(row)+'\n');log.flush()
            if update%10==0:
                print(f'update={update} loss={metrics["loss"]:.6f}',flush=True)
            if update%cfg['checkpoint_interval']==0:
                save_checkpoint(out/f'update_{update:06d}.pt',model,optimizer,sampler,update,cfg,extra)
    save_checkpoint(out/'last.pt',model,optimizer,sampler,target,cfg,extra)
    torch.cuda.synchronize()
    result={'updates':target,'start_update':start,'planned_updates':cfg['updates'],
            'training_complete':target==cfg['updates'],'last_sha256':sha256(out/'last.pt'),
            'elapsed_s':time.monotonic()-begin,'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
            'initial_validation':initial,'final_validation':row.get('validation'),'best':extra,
            'scope':cfg['scope']}
    write_json(out/'result.json',result)
    return result


def evaluate(cfg, checkpoint, out, seeds):
    import gymnasium as gym
    import gym_pusht  # noqa: F401
    configure(cfg['seed'])
    weights=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert weights['signature']==signature(cfg), 'Checkpoint configuration/source mismatch'
    stats=read_json(cfg['stats'])['stats']
    tensors={k:{n:torch.tensor(v[n],dtype=torch.float32) for n in ('mean','std')} for k,v in stats.items()}
    model=make_model(cfg,tensors,initialize=False)
    model.load_state_dict(weights['model'],strict=True)
    del weights
    model.eval()
    freeze(out,cfg,type('DataHashes',(),{'hashes':{}})())
    write_json(out/'evaluation.json',{'checkpoint':str(checkpoint),'sha256':sha256(checkpoint),
        'seeds':list(seeds),'max_episode_steps':300,'success':'coverage > 0.95',
        'action_bounds':'clip [0,512], every changed action logged','execution_steps':cfg['execution_steps']})
    results=[]
    for seed in seeds:
        folder=out/f'seed_{seed}';folder.mkdir()
        row={'seed':seed,'success':False,'error':None,'steps':0,'clipped_actions':0}
        env=None;frames=[]
        try:
            env=gym.make('gym_pusht/PushT-v0',obs_type='pixels_agent_pos',render_mode='rgb_array')
            obs,info=env.reset(seed=int(seed));model.reset()
            assert len(model._action_queue)==0
            frames.append(obs['pixels'].copy());max_cov=float(info.get('coverage',0))
            t0=time.monotonic()
            with (folder/'steps.jsonl').open('x') as log:
                import json
                for t in range(300):
                    batch={'observation.image':torch.from_numpy(obs['pixels'].copy()).permute(2,0,1).unsqueeze(0).cuda().float()/255,
                           'observation.state':torch.from_numpy(obs['agent_pos'].copy()).unsqueeze(0).cuda().float()}
                    action=model.select_action(batch).cpu().numpy()[0]
                    if not np.isfinite(action).all():raise FloatingPointError('Nonfinite predicted action')
                    executed=np.clip(action,0,512).astype(np.float32)
                    row['clipped_actions']+=int(not np.array_equal(action,executed))
                    obs,reward,terminated,truncated,info=env.step(executed)
                    frames.append(obs['pixels'].copy())
                    assert bool(terminated)==bool(info['is_success'])
                    assert bool(info['is_success'])==(info['coverage']>0.95)
                    assert np.isclose(reward,np.clip(info['coverage']/0.95,0,1))
                    max_cov=max(max_cov,float(info['coverage']))
                    row.update(steps=t+1,success=bool(info['is_success']),terminated=bool(terminated),
                               truncated=bool(truncated),final_coverage=float(info['coverage']),max_coverage=max_cov)
                    log.write(json.dumps({'step':t+1,'raw_action':action.tolist(),'action':executed.tolist(),
                        'state':obs['agent_pos'].tolist(),'reward':float(reward),'coverage':float(info['coverage']),
                        'terminated':bool(terminated),'truncated':bool(truncated)})+'\n');log.flush()
                    if terminated or truncated:break
            row['elapsed_s']=time.monotonic()-t0
            row['reason']='success' if row['success'] else 'timeout' if row['truncated'] else 'step_limit'
        except Exception as exc:
            import traceback
            row.update(error=repr(exc),reason='exception')
            (folder/'error.txt').write_text(traceback.format_exc())
        finally:
            if env is not None:env.close()
            write_json(folder/'result.json',row)
            if frames:
                try:
                    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
                        '-s','96x96','-r','10','-i','pipe:0','-an','-c:v','libx264','-pix_fmt','yuv420p',str(folder/'rollout.mp4')],
                        input=np.stack(frames).tobytes(),check=True)
                except Exception as exc:
                    row.update(error=repr(exc),reason='video_exception')
                    write_json(folder/'result.json',row)
            results.append(row)
            write_json(out/'result.json',{'scope':'diagnostic development episodes, not final test',
                'planned_episodes':len(seeds),'completed_episodes':len(results),
                'successes':sum(r['success'] for r in results),'exceptions':sum(r['error'] is not None for r in results),
                'episodes':results})
    return results
