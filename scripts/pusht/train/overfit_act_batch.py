"""Compare first/final ACT decoder heads on one fixed training sample."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


@contextmanager
def select_layer(policy, index):
    """Keep the patched caller's [-1] contract; expose exactly one selected layer."""
    def select(_module, _inputs, output):
        if output.ndim != 4 or output.shape[0] != 7:
            raise RuntimeError('expected all seven decoder outputs')
        return output[index].unsqueeze(0)
    handle = policy.model.transformer.register_forward_hook(select)
    try:
        yield
    finally:
        handle.remove()


def state_digest(state):
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def run_variant(policy, batch, args, out, stats):
    import numpy as np
    import torch
    from mlpj.pusht.act_training import valid_act_losses
    image, qpos, actions, mask = batch
    optimizer = policy.configure_optimizers()
    if optimizer.state:
        raise RuntimeError('optimizer must start empty')
    device_ids = [0] if image.is_cuda else []
    valid = (~mask[0]).cpu().numpy()
    target = actions[0].cpu().numpy()*stats['action_std']+stats['action_mean']
    snapshots = {'target_raw':target, 'is_pad':mask[0].cpu().numpy()}
    metrics = []

    def evaluate(update):
        policy.eval()
        captured = {}
        def capture(_module, _inputs, output):
            captured['prediction'] = output.detach()
        handle = policy.model.action_head.register_forward_hook(capture)
        try:
            with torch.random.fork_rng(devices=device_ids):
                torch.manual_seed(args.seed+1000)
                with torch.no_grad():
                    losses = valid_act_losses(policy(qpos,image,actions,mask),mask,10)
                    posterior = captured['prediction'][0].cpu().numpy()
                    prior = policy(qpos,image)[0].cpu().numpy()
        finally:
            handle.remove()
        row = {'kind':'eval','update':update, **{k:float(v) for k,v in losses.items()}}
        for name, pred in [('prior',prior),('posterior',posterior)]:
            raw = pred*stats['action_std']+stats['action_mean']
            snapshots[f'{name}_{update}_raw'] = raw
            error = np.abs(raw-target)[valid]
            row[name+'_raw_l1'] = float(error.mean())
            row[name+'_raw_l1_by_dim'] = error.mean(0).tolist()
            row[name+'_normalized_l1'] = float(np.abs(pred-actions[0].cpu().numpy())[valid].mean())
            adjacent = valid[:-1]&valid[1:]
            row[name+'_temporal_error_by_dim'] = (
                np.abs(np.diff(raw,axis=0)-np.diff(target,axis=0))[adjacent].mean(0).tolist()
                if adjacent.any() else None)
        return row

    def record(row):
        metrics.append(row)
        with (out/'metrics.jsonl').open('a') as f:
            f.write(json.dumps(row,allow_nan=False)+'\n')
        if row['kind']=='eval' or row['update']%args.log_every==0:
            print(f"[{out.name}] {row['kind']} update={row['update']} l1={row['l1']:.6f} "
                  f"kl={row['kl']:.6f} loss={row['loss']:.6f}",flush=True)

    record(evaluate(0))
    for update in range(1,args.updates+1):
        policy.train()
        # Same stochastic sequence for both arms, independent of evaluation frequency.
        torch.manual_seed(args.seed+update)
        optimizer.zero_grad(set_to_none=True)
        losses = valid_act_losses(policy(qpos,image,actions,mask),mask,10)
        if not all(torch.isfinite(v).all() for v in losses.values()):
            raise RuntimeError('nonfinite loss')
        losses['loss'].backward()
        gradients = []
        for layer in policy.model.transformer.decoder.layers:
            grads = [p.grad for p in layer.parameters()]
            gradients.append({'norm':sum(float(g.detach().square().sum()) for g in grads if g is not None)**.5,
                              'none_tensors':sum(g is None for g in grads)})
        norm = torch.nn.utils.clip_grad_norm_(policy.parameters(),1.0,error_if_nonfinite=True)
        optimizer.step()
        record({'kind':'train','update':update,**{k:float(v.detach()) for k,v in losses.items()},
                'grad_norm_before_clip':float(norm),'decoder_gradients':gradients})
        if update%args.eval_every==0 or update==args.updates:
            record(evaluate(update))
    torch.save(policy.state_dict(),out/'policy_last.ckpt')
    np.savez_compressed(out/'trajectories.npz',**snapshots)
    return metrics


def plot_comparison(out, results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig, axes = plt.subplots(2,3,figsize=(15,8))
    for name, rows in results.items():
        for kind,style in [('train','-'),('eval','--')]:
            subset = [r for r in rows if r['kind']==kind]
            for ax,key in zip(axes[0],['l1','kl','loss']):
                ax.plot([r['update'] for r in subset],[r[key] for r in subset],style,label=f'{name} {kind}')
                ax.set_title(key);ax.set_xlabel('updates');ax.legend()
        arrays = np.load(out/name/'trajectories.npz')
        for ax,dim in zip(axes[1],[1,8,6]):
            ax.plot(arrays[f'prior_{rows[-1]["update"]}_raw'][:,dim],label=f'{name} prior')
            ax.plot(arrays[f'posterior_{rows[-1]["update"]}_raw'][:,dim],ls='--',label=f'{name} posterior')
    for ax,dim in zip(axes[1],[1,8,6]):
        ax.plot(arrays['target_raw'][:,dim],color='black',label='target')
        ax.set_title(['left joint 2','right joint 2','left gripper'][[1,8,6].index(dim)])
        ax.set_xlabel('chunk position');ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/'comparison.png');plt.close(fig)


def main(args):
    if min(args.updates,args.eval_every,args.log_every)<=0 or args.timestep<0:
        raise ValueError('updates/intervals must be positive; timestep must be nonnegative')
    if not args.prepare_only and not args.gpu_uuid:
        raise ValueError('--gpu-uuid required for model computation')
    out = args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    os.environ['ACT_ACTION_DIM']='14'
    if args.gpu_uuid:
        os.environ['CUDA_VISIBLE_DEVICES']=args.gpu_uuid
    up = ROOT/'third_party/pusht/RoboDojo/XPolicyLab'
    sys.path[:0]=[str(ROOT/'src'),str(up/'policy/ACT'),str(up)]
    import numpy as np
    import torch
    import yaml
    from mlpj.pusht.act_data import ACT_CAMERA_NAMES, load_joint_episodes
    from mlpj.pusht.act_dataset import PushTACTDataset
    run = args.reference_run.resolve()
    frozen = yaml.safe_load((run/'parameters.yaml').read_text())
    split = json.loads((ROOT/'configs/pusht/splits_v1.json').read_text())
    if (frozen['train_episode_ids']!=split['train50'] or
            frozen['stats_episode_ids']!=split['train50'] or args.episode not in split['train50']):
        raise ValueError('reference must use fixed train50 data/statistics; sample must be in train50')
    cfg = dict(frozen['model'])
    if tuple(cfg['camera_names']) != ACT_CAMERA_NAMES:
        raise ValueError('camera order differs from the dataset contract')
    if cfg['dec_layers']!=7 or cfg['chunk_size']!=50:
        raise ValueError('expected seven layers and horizon 50')
    base = ROOT/'data/pusht/robodojo_demos/1127bda94f17/data/RoboDojo/push_T/arx_x5/data'
    with (run/'dataset_stats.pkl').open('rb') as f:
        stats = pickle.load(f)
    dataset = PushTACTDataset(base,load_joint_episodes(base,[args.episode]),[args.episode],stats,50)
    sample = dataset.get_at(args.episode,args.timestep)
    if int((~sample[3]).sum())<2:
        raise ValueError('select at least two valid actions for temporal diagnostics')
    batch = [t[None] for t in sample]
    source_dir = out/'sources';source_dir.mkdir()
    paths = [Path(__file__),ROOT/'configs/pusht/splits_v1.json',run/'parameters.yaml',run/'dataset_stats.pkl',
             base/f'episode_{args.episode:07d}.hdf5',
             *(ROOT/'src/mlpj/pusht'/n for n in ['act_data.py','act_dataset.py','act_training.py']),
             *(up/'policy/ACT'/n for n in ['detr/act_policy.py','detr/main.py','detr/models/transformer.py','detr/models/detr_vae.py'])]
    hashes = {str(p.relative_to(ROOT)):digest(p) for p in paths}
    for i,p in enumerate(paths):
        if p.suffix in ('.py','.yaml','.json'):
            shutil.copy2(p,source_dir/f'{i}_{p.name}')
    (source_dir/'xpolicylab.diff').write_text(subprocess.check_output(['git','diff','HEAD'],cwd=up,text=True))
    torch.save(batch,out/'input_batch.pt')
    shutil.copy2(run/'dataset_stats.pkl',out/'dataset_stats.pkl')
    if hashes[str((base/f'episode_{args.episode:07d}.hdf5').relative_to(ROOT))] != frozen['data_sha256'][str(args.episode)]:
        raise ValueError('sample HDF5 differs from reference training data')
    parameters = {'scope':'fixed training batch diagnostic; no valid20/heldout evaluation',
        'args':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        'model':cfg,'source_sha256':hashes,'head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'xpolicylab_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=up,text=True).strip(),
        'initialization':'fresh ACT/ImageNet backbone; no trained checkpoint loaded',
        'layer_selection':{'first':0,'final':-1},'clip_norm':1.0,'kl_weight':10,
        'camera_order':list(ACT_CAMERA_NAMES),
        'valid_actions':int((~sample[3]).sum()),'torch':str(torch.__version__)}
    (out/'parameters.yaml').write_text(yaml.safe_dump(parameters,sort_keys=False))
    if args.prepare_only:
        (out/'result.json').write_text(json.dumps({'ok':True,'prepared_only':True,'valid_actions':parameters['valid_actions']},indent=2))
        print('PREPARED',out,flush=True);return
    if torch.cuda.is_initialized():
        raise RuntimeError('CUDA initialized before idle guard')
    gpu = subprocess.check_output(['nvidia-smi','-i',args.gpu_uuid,'--query-gpu=uuid,memory.used,utilization.gpu',
                                  '--format=csv,noheader,nounits'],text=True)
    (out/'gpu-before.txt').write_text(gpu)
    uuid,used,util = [s.strip() for s in gpu.strip().split(',')]
    if uuid!=args.gpu_uuid or int(used)>=10 or int(util)!=0:
        raise RuntimeError('GPU not idle: '+gpu)
    from detr.act_policy import ACTPolicy
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    batch = [t.cuda() for t in batch]
    initial = None;results={};initial_hashes={}
    for name,index in [('first',0),('final',-1)]:
        torch.manual_seed(args.seed);np.random.seed(args.seed)
        policy = ACTPolicy(cfg,model_cfg=argparse.Namespace(**cfg)).cuda()
        if initial is None:
            initial = {n:p.detach().cpu().clone() for n,p in policy.state_dict().items()}
        else:
            policy.load_state_dict(initial,strict=True)
        initial_hashes[name]=state_digest(policy.state_dict())
        if name=='final' and initial_hashes[name]!=initial_hashes['first']:
            raise RuntimeError('initial states differ')
        variant_out=out/name;variant_out.mkdir()
        with select_layer(policy,index):
            results[name]=run_variant(policy,batch,args,variant_out,stats)
        del policy
        import gc
        gc.collect();torch.cuda.empty_cache()
    if initial_hashes['first']!=initial_hashes['final']:
        raise RuntimeError('initial states differ')
    if any(digest(p)!=hashes[str(p.relative_to(ROOT))] for p in paths):
        raise RuntimeError('input/source changed during experiment')
    plot_comparison(out,results)
    (out/'result.json').write_text(json.dumps({'ok':True,'initial_sha256':initial_hashes,
        'final_metrics':{k:v[-1] for k,v in results.items()},
        'checkpoint_sha256':{k:digest(out/k/'policy_last.ckpt') for k in results},
        'source_files_unchanged':True},indent=2,allow_nan=False)+'\n')
    print('RESULT',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference-run',type=Path,default=Path('outputs/pusht/train/train50_v1'))
    p.add_argument('--episode',type=int,default=79)
    p.add_argument('--timestep',type=int,default=0)
    p.add_argument('--updates',type=int,default=500)
    p.add_argument('--eval-every',type=int,default=50)
    p.add_argument('--log-every',type=int,default=10)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--gpu-uuid')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--prepare-only',action='store_true')
    # Required for deterministic CUDA matrix operations, before CUDA initialization.
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    main(p.parse_args())
