"""Evaluate execution horizons without changing historical checkpoint signatures.

Training configuration/source checks remain strict; only the loaded policy queue
length changes. The original configuration and inference override are both saved.
"""
import argparse
import os
from pathlib import Path
import subprocess
import time
from mlpj.pusht.pusht2d.bootstrap import prepare


def check_queue(model, out):
    """Check real-image predictions and queue refill timing for every horizon."""
    import gymnasium as gym
    env = gym.make('gym_pusht/PushT-v0', obs_type='pixels_agent_pos', render_mode='rgb_array')
    try:
        obs, _ = env.reset(seed=800000)
        batch = {'observation.image':torch.from_numpy(obs['pixels'].copy()).permute(2,0,1).unsqueeze(0).cuda().float()/255,
                 'observation.state':torch.from_numpy(obs['agent_pos'].copy()).unsqueeze(0).cuda().float()}
        original = model.config.n_action_steps
        checks = []
        with torch.no_grad():
            reference = model.predict_action_chunk(batch)
            assert reference.shape == (1,100,2) and torch.isfinite(reference).all()
            for horizon in (8,16,32):
                model.config.n_action_steps = horizon
                model.reset()
                calls = []
                hook = model.model.register_forward_hook(lambda *args: calls.append(1))
                try:
                    for i in range(horizon):
                        action = model.select_action(batch)
                        torch.testing.assert_close(action, reference[:,i], rtol=0, atol=0)
                    assert len(calls) == 1 and len(model._action_queue) == 0
                    model.select_action(batch)
                    assert len(calls) == 2 and len(model._action_queue) == horizon-1
                finally:
                    hook.remove()
                checks.append({'execution_steps':horizon,'prediction_shape':list(reference.shape),
                               'exact_action_prefix':True,'refill_calls':len(calls)})
        model.config.n_action_steps = original
        model.reset()
        write_json(out/'queue_check.json',checks)
    finally:
        env.close()


def evaluate(cfg, checkpoint, out, seeds, execution_steps):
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
    assert model.config.temporal_ensemble_coeff is None
    model.config.n_action_steps = execution_steps
    model.reset()
    freeze(out,cfg,type('DataHashes',(),{'hashes':{}})())
    write_json(out/'evaluation.json',{'checkpoint':str(checkpoint),'sha256':sha256(checkpoint),
        'seeds':list(seeds),'max_episode_steps':300,'success':'coverage > 0.95',
        'action_bounds':'clip [0,512], every changed action logged','execution_steps':execution_steps, 'training_execution_steps':cfg['execution_steps'],
        'chunk_size':cfg['chunk_size'], 'fps':10, 'temporal_ensemble':False,
        'runner_sha256':sha256(__file__)})
    (out/'runner_source.py').write_bytes(Path(__file__).read_bytes())
    check_queue(model, out)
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
            print(f"seed={seed} steps={row['steps']} success={row['success']} error={row['error']}", flush=True)
            write_json(out/'result.json',{'scope':'diagnostic development episodes, not final test',
                'planned_episodes':len(seeds),'completed_episodes':len(results),
                'successes':sum(r['success'] for r in results),'exceptions':sum(r['error'] is not None for r in results),
                'episodes':results})
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--checkpoint-sha256', required=True)
    p.add_argument('--execution-steps', type=int, choices=(8,16,32), required=True)
    p.add_argument('--seeds', type=int, nargs='+', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--gpu-uuid', help='Explicit GPU: allow <=32MiB graphics-only overhead, zero utilization, no compute processes')
    a = p.parse_args()
    if len(set(a.seeds)) != len(a.seeds) or any(s < 800000 or s > 800099 for s in a.seeds):
        p.error('Only unique development seeds 800000..800099 are allowed')
    from mlpj.pusht.pusht2d.data import sha256 as hash_file, read_json as read
    if hash_file(a.checkpoint) != a.checkpoint_sha256:
        p.error('Checkpoint SHA256 mismatch')
    cfg = read(a.config)
    if cfg['chunk_size'] != 100 or cfg['execution_steps'] != 16:
        p.error('Expected frozen training chunk100/execution16 configuration')
    if a.gpu_uuid:
        out = Path(a.output)
        if out.exists():
            raise FileExistsError(out)
        rows = subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'], text=True)
        apps = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'], text=True)
        selected = [r.split(',') for r in rows.splitlines() if r.split(',')[0].strip() == a.gpu_uuid]
        if len(selected) != 1 or int(selected[0][1]) > 32 or int(selected[0][2]) != 0 or a.gpu_uuid in apps:
            raise RuntimeError('Explicit GPU must have <=32MiB overhead, zero utilization and no compute apps')
        os.environ.update(CUDA_VISIBLE_DEVICES=a.gpu_uuid, SDL_VIDEODRIVER='dummy', SDL_AUDIODRIVER='dummy',
                          HF_HUB_OFFLINE='1', WANDB_MODE='disabled', CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='2')
        out.mkdir(parents=True, exist_ok=False)
        (out/'gpu-before.csv').write_text(rows)
        (out/'compute-apps-before.txt').write_text(apps)
    else:
        out = prepare(a.output)
    global torch, np, configure, signature, make_model, freeze, write_json, read_json, sha256
    import torch
    import numpy as np
    from mlpj.pusht.pusht2d.runtime import configure, signature, make_model, freeze
    from mlpj.pusht.pusht2d.data import write_json, read_json, sha256
    result = evaluate(cfg, a.checkpoint, out, a.seeds, a.execution_steps)
    if any(r['error'] for r in result):
        raise RuntimeError('Exceptions retained in planned denominator')


if __name__ == '__main__':
    main()
