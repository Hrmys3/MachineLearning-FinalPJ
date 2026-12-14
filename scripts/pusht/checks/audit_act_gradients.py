"""Separate ACT reconstruction/KL gradients and audit one disposable optimizer step."""
import argparse
import json
import os
import pickle
import shutil
import subprocess
import sys
from pathlib import Path

from audit_act_queries import ROOT, sha
from mlpj.pusht.decoder import add_decoder_argument, audit_layer, configure_decoder


def main(args):
    out = args.output.resolve()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_uuid
    os.environ['ACT_ACTION_DIM'] = '14'
    up = ROOT / 'third_party/pusht/RoboDojo/XPolicyLab'
    sys.path[:0] = [str(ROOT/'src'), str(up/'policy/ACT'), str(up)]
    import yaml
    run = args.run_dir.resolve()
    frozen = yaml.safe_load((run/'parameters.yaml').read_text())
    decoder_output_layer = audit_layer(run, frozen, args.decoder_output_layer)

    import torch
    from detr.act_policy import ACTPolicy
    from mlpj.pusht.act_data import load_joint_episodes
    from mlpj.pusht.act_dataset import PushTACTDataset
    from mlpj.pusht.act_training import valid_act_losses

    out.mkdir(parents=True, exist_ok=False)
    assert 79 in frozen['train_episode_ids']
    base = ROOT/'data/pusht/robodojo_demos/1127bda94f17/data/RoboDojo/push_T/arx_x5/data'
    sources = [Path(__file__), Path(__file__).with_name('audit_act_queries.py'),
               run/'parameters.yaml', run/'dataset_stats.pkl', run/'policy_best.ckpt',
               base/'episode_0000079.hdf5', ROOT/'src/mlpj/pusht/act_training.py',
               ROOT/'src/mlpj/pusht/act_dataset.py', ROOT/'src/mlpj/pusht/act_data.py',
               ROOT/'src/mlpj/pusht/decoder.py',
               *[up/'policy/ACT'/p for p in ('detr/act_policy.py','detr/main.py',
                 'detr/models/transformer.py','detr/models/detr_vae.py')]]
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in sources}
    shutil.copy2(__file__, out/Path(__file__).name)
    with (run/'dataset_stats.pkl').open('rb') as f:
        stats = pickle.load(f)
    ds = PushTACTDataset(base, load_joint_episodes(base,[79]), [79], stats, 50)
    sample = ds.get_at(79,0)
    torch.save(sample, out/'input_batch.pt')
    before = subprocess.check_output(['nvidia-smi','-i',args.gpu_uuid,
        '--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'], text=True)
    (out/'gpu-before.txt').write_text(before)
    u,m,v = [x.strip() for x in before.strip().split(',')]
    if u != args.gpu_uuid or int(m)>=10 or int(v)!=0:
        raise RuntimeError('GPU not idle: '+before)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = dict(frozen['model'])
    policy = ACTPolicy(cfg, model_cfg=argparse.Namespace(**cfg)).cuda().train()
    configure_decoder(policy.model, decoder_output_layer)
    loaded = policy.load_state_dict(torch.load(run/'policy_best.ckpt',map_location='cuda:0',weights_only=True))
    optimizer = policy.configure_optimizers()
    assert len(optimizer.state)==0
    params = dict(policy.named_parameters())
    active = {n:p for n,p in params.items() if p.requires_grad}
    groups = {id(p):i for i,g in enumerate(optimizer.param_groups) for p in g['params']}
    saved = {n:p.detach().cpu().clone() for n,p in params.items()}
    report = {n:{'requires_grad':p.requires_grad,'optimizer_group':groups.get(id(p)),
                 'parameter_norm':float(p.detach().norm())} for n,p in params.items()}
    image,qpos,action,mask = [t[None].cuda() for t in sample]
    torch.manual_seed(0)
    losses = valid_act_losses(policy(qpos,image,action,mask),mask,10)

    def describe(g):
        if g is None:
            return {'none':True,'norm':0.0,'nonzero':0}
        assert torch.isfinite(g).all()
        return {'none':False,'norm':float(g.norm()),'nonzero':int(torch.count_nonzero(g)),
                'mean':float(g.mean()),'std':float(g.std(unbiased=False)),
                'max_abs':float(g.abs().max())}

    for key in ('l1','kl'):
        grads = torch.autograd.grad(losses[key],tuple(active.values()),retain_graph=True,allow_unused=True)
        for n,g in zip(active,grads):
            report[n][key] = describe(g)
        del grads
        print('GRADIENT_DONE',key,flush=True)
    optimizer.zero_grad(set_to_none=True)
    losses['loss'].backward()
    for n,p in active.items():
        report[n]['total'] = describe(p.grad)
    grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(),1.0,error_if_nonfinite=True)
    for n,p in active.items():
        report[n]['clipped'] = describe(p.grad)
    optimizer.step()
    for n,p in params.items():
        after = p.detach().cpu()
        delta = after-saved[n]
        report[n]['update_norm'] = float(delta.norm())
        report[n]['update_max_abs'] = float(delta.abs().max())
        report[n]['relative_update'] = float(delta.norm())/(report[n]['parameter_norm']+1e-30)
        if p.grad is not None and torch.count_nonzero(p.grad)==0:
            group = optimizer.param_groups[groups[id(p)]]
            expected = saved[n]*(1-group['lr']*group['weight_decay'])
            report[n]['weight_decay_only_max_error'] = float((after-expected).abs().max())
    prefixes = {'decoder_'+str(i+1):'model.transformer.decoder.layers.'+str(i)+'.' for i in range(7)}
    prefixes.update({k:'model.'+v for k,v in {'query':'query_embed.', 'action_head':'action_head.',
        'cvae_encoder':'encoder.','latent_out':'latent_out_proj.','latent_mu_logvar':'latent_proj.',
        'vision':'backbones.','state':'input_proj_robot_state.'}.items()})
    summary = {}
    for name,prefix in prefixes.items():
        rows = [r for n,r in report.items() if n.startswith(prefix)]
        summary[name] = {'tensors':len(rows),'update_norm':sum(r['update_norm']**2 for r in rows)**.5}
        for key in ('l1','kl','total'):
            summary[name][key] = {'norm':sum(r.get(key,{}).get('norm',0)**2 for r in rows)**.5,
                'nonzero_tensors':sum(r.get(key,{}).get('nonzero',0)>0 for r in rows),
                'none_tensors':sum(r.get(key,{}).get('none',True) for r in rows)}
    assert all(sha(p)==hashes[str(p.relative_to(ROOT))] for p in sources)
    result = {'scope':'one training-mode batch; fresh optimizer, not historical optimizer replay',
        'decoder_output_layer':decoder_output_layer,
        'episode':79,'timestep':0,'seed':0,'valid_actions':int((~mask).sum()),
        'sha256':hashes,'load':str(loaded),'torch':torch.__version__,'gpu_uuid':args.gpu_uuid,
        'head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'losses':{k:float(v.detach()) for k,v in losses.items()},'clip_norm_before':float(grad_norm),
        'optimizer':type(optimizer).__name__,
        'optimizer_groups':[{k:v for k,v in g.items() if k!='params'} for g in optimizer.param_groups],
        'parameters':report,'modules':summary,'source_files_unchanged':True}
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'losses':result['losses'],'modules':summary},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    add_decoder_argument(p)
    p.add_argument('--gpu-uuid',required=True)
    p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
