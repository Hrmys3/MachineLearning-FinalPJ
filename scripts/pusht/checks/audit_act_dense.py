"""Dense fixed valid20 audit, without checkpoint selection or training."""
import argparse
import gc
import hashlib
import json
import os
import pickle
from pathlib import Path
import shutil
import subprocess
import sys

from mlpj.pusht.decoder import add_decoder_argument, audit_layer, configure_decoder

ROOT=Path(__file__).resolve().parents[3]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def positions(length):
    return sorted(set(range(0,length,25))|{0,length//2,length-1})


def measure(pred,target,std):
    import numpy as np
    e=np.abs(pred-target)
    return {'raw_by_dim':e.mean(0).tolist(),'raw_l1':float(e.mean()),
            'normalized_l1':float((e/std).mean()),
            'temporal_by_dim':np.abs(np.diff(pred,axis=0)-np.diff(target,axis=0)).mean(0).tolist() if len(target)>1 else None}


def aggregate(rows):
    import numpy as np
    result={}
    for mode in rows[0]['modes']:
        per_episode=[]
        for eid in sorted({r['episode'] for r in rows}):
            rr=[r for r in rows if r['episode']==eid]
            per_episode.append(np.average([r['modes'][mode]['raw_by_dim'] for r in rr],axis=0,weights=[r['valid'] for r in rr]))
        raw=np.mean(per_episode,axis=0)
        result[mode]={'episode_equal_raw_l1':float(raw.mean()),'episode_equal_raw_by_dim':raw.tolist(),
            'element_weighted_raw_l1':float(np.average([r['modes'][mode]['raw_l1'] for r in rows],weights=[r['valid'] for r in rows])),
            'element_weighted_normalized_l1':float(np.average([r['modes'][mode]['normalized_l1'] for r in rows],weights=[r['valid'] for r in rows]))}
    return result


def historical_validation_l1(policy, dataset, positions, batch_size, device):
    import torch
    weighted = 0.0
    count = 0
    with torch.no_grad():
        for start in range(0, len(positions), batch_size):
            samples = [dataset.get_at(i, t) for i, t in positions[start:start + batch_size]]
            im, q, a, mask = [torch.stack([sample[j] for sample in samples]).to(device) for j in range(4)]
            losses = policy(q, im, a, mask)
            n = int((~mask).sum())
            corrected = losses['l1'] * (mask.numel() / n)
            weighted += float(corrected) * n
            count += n
    return weighted / count


def main(args):
    if args.max_existing_gpu_mib < 0 or not 0 <= args.max_existing_gpu_utilization <= 100:
        raise ValueError('invalid authorized GPU usage limits')
    if args.device == 'cuda':
        if not args.gpu_uuid:
            raise ValueError('--gpu-uuid required for CUDA')
        os.environ['CUDA_VISIBLE_DEVICES']=args.gpu_uuid
    else:
        os.environ['CUDA_VISIBLE_DEVICES']=''
    device = 'cuda:0' if args.device == 'cuda' else 'cpu'
    os.environ['ACT_ACTION_DIM']='14'
    up=ROOT/'third_party/pusht/RoboDojo/XPolicyLab'
    sys.path[:0]=[str(ROOT/'src'),str(up/'policy/ACT'),str(up)]
    import yaml

    # A comparison may include both first-layer and final-layer checkpoints.
    runs = args.runs or [Path('outputs/pusht/train/train20_decoder_final_v1'), Path('outputs/pusht/train/train50_decoder_final_v1')]
    checkpoints = []
    for path in runs:
        run = (ROOT / path).resolve()
        frozen = yaml.safe_load((run/'parameters.yaml').read_text())
        decoder_output_layer = audit_layer(run, frozen, args.decoder_output_layer)
        checkpoints.append((run, frozen, decoder_output_layer))

    import numpy as np
    import torch
    from torchvision.transforms import Normalize
    from detr.act_policy import ACTPolicy
    from mlpj.pusht.act_data import load_joint_episodes
    from mlpj.pusht.act_dataset import PushTACTDataset

    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,out/Path(__file__).name)
    split=json.loads((ROOT/'configs/pusht/splits_v1.json').read_text())
    ids=split['valid20']
    base=ROOT/'data/pusht/robodojo_demos/1127bda94f17/data/RoboDojo/push_T/arx_x5/data'
    episodes=load_joint_episodes(base,ids)
    plan=[(i,t) for i in ids for t in positions(len(episodes[i][0]))]
    (out/'positions.json').write_text(json.dumps(plan)+'\n')
    manifest={'max_existing_gpu_mib': args.max_existing_gpu_mib, 'max_existing_gpu_utilization': args.max_existing_gpu_utilization, 'positions_sha256':sha(out/'positions.json'),'data_sha256':{str(i):sha(base/f'episode_{i:07d}.hdf5') for i in split['train50']+ids},
        'decoder_output_layers': {run.name: layer for run, _, layer in checkpoints},
        'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),up/'policy/ACT/detr/models/detr_vae.py',up/'policy/ACT/detr/models/transformer.py',ROOT/'src/mlpj/pusht/act_data.py',ROOT/'src/mlpj/pusht/act_dataset.py', ROOT/'src/mlpj/pusht/residual_data.py', ROOT/'src/mlpj/pusht/decoder.py']},'models':{}}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    if args.device == 'cuda':
        before=subprocess.check_output(['nvidia-smi','-i',args.gpu_uuid,'--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        (out/'gpu-before.txt').write_text(before)
        u,m,v=[x.strip() for x in before.strip().split(',')]
        if u!=args.gpu_uuid or int(m)>args.max_existing_gpu_mib or int(v)>args.max_existing_gpu_utilization:
            raise RuntimeError('GPU exceeds explicitly authorized existing usage')
    torch.set_num_threads(4);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    normalize=Normalize([.485,.456,.406],[.229,.224,.225])
    results={}
    for run, frozen, decoder_output_layer in checkpoints:
        label = run.name
        budget = frozen['budget']
        representation = frozen.get('action_representation', 'absolute')
        assert frozen['train_episode_ids']==split[budget] and frozen['valid_episode_ids']==ids
        for i in split[budget]+ids:assert manifest['data_sha256'][str(i)]==frozen['data_sha256'][str(i)]
        with (run/'dataset_stats.pkl').open('rb') as f:stats=pickle.load(f)
        train=load_joint_episodes(base,split[budget]);median=np.median(np.concatenate([v[1] for v in train.values()]),axis=0);del train
        dataset_class = PushTACTDataset
        if representation == 'residual':
            from mlpj.pusht.residual_data import ResidualDataset
            dataset_class = ResidualDataset
        elif representation != 'absolute':
            raise ValueError(representation)
        ds=dataset_class(base,episodes,ids,stats,50)
        cfg=dict(frozen['model']);torch.manual_seed(0)
        if args.device == 'cpu':
            from detr.models import build_ACT_model
            class CPUAuditPolicy(ACTPolicy):
                def __init__(self, config):
                    torch.nn.Module.__init__(self)
                    self.model = build_ACT_model(argparse.Namespace(**config))
                    self.kl_weight = config['kl_weight']
            # Same network and inherited forward; omit upstream's unconditional CUDA optimizer factory.
            policy = CPUAuditPolicy(cfg).eval()
        else:
            policy=ACTPolicy(cfg,model_cfg=argparse.Namespace(**cfg)).to(device).eval()
        configure_decoder(policy.model, decoder_output_layer)
        policy.load_state_dict(torch.load(run/'policy_best.ckpt',map_location=device,weights_only=True))
        dest=out/label;dest.mkdir();all_rows=[]
        manifest['models'][label]={n:sha(run/n) for n in ['policy_best.ckpt','dataset_stats.pkl','parameters.yaml']}
        # Exact historical RNG consumption and ordering for the original 60 observations.
        torch.manual_seed(frozen['seed']+1000)
        historical_l1 = historical_validation_l1(policy, ds, frozen['fixed_validation_positions'], frozen.get('validation_batch_size', frozen['batch_size']), device)
        for i in ids:
            arrays={};rows=[];length=len(episodes[i][0])
            for t in positions(length):
                im,q,a,mask=ds.get_at(i,t);n=int((~mask).sum())
                target=episodes[i][1][t:t+n];current=episodes[i][0][t]
                with torch.no_grad():
                    qi=q[None].to(device);imi=normalize(im[None].to(device))
                    prior=policy.model(qi,imi,None)[0][0].cpu().numpy()*stats['action_std']+stats['action_mean']
                    torch.manual_seed(1000+i*10000+t)
                    post=policy.model(qi,imi,None,a[None].to(device),mask[None].to(device))[0][0].cpu().numpy()*stats['action_std']+stats['action_mean']
                if representation == 'residual':
                    prior += current
                    post += current
                predictions={'prior':prior[:n],'posterior':post[:n],'current':np.tile(current,(n,1)),'median':np.tile(median,(n,1))}
                assert all(np.isfinite(x).all() for x in predictions.values())
                row={'episode':i,'timestep':t,'length':length,'valid':n,'original_position':t in {0,length//2,length-1},
                    'modes':{k:measure(v,target,stats['action_std']) for k,v in predictions.items()},
                    'prior_posterior_max':float(np.abs(prior[:n]-post[:n]).max())}
                arrays[f'target_{t}']=target
                for k in ['prior','posterior']:arrays[f'{k}_{t}']=predictions[k]
                rows.append(row)
            np.savez_compressed(dest/f'episode_{i:07d}.npz',**arrays)
            with (dest/'metrics.jsonl').open('a') as f:
                for row in rows:f.write(json.dumps(row,allow_nan=False)+'\n')
            all_rows+=rows
            print(budget,'episode',i,'positions',len(rows),flush=True)
        groups={'dense':all_rows,'original60':[r for r in all_rows if r['original_position']],
            'first':[r for r in all_rows if r['timestep']==0],
            'middle':[r for r in all_rows if r['timestep']==r['length']//2],
            'last':[r for r in all_rows if r['timestep']==r['length']-1],
            'full':[r for r in all_rows if r['valid']==50],'tail':[r for r in all_rows if r['valid']<50]}
        expected=json.loads((run/'result.json').read_text())['best_valid_l1']
        if args.device == 'cuda':
            assert abs(historical_l1-expected)<1e-5,(historical_l1,expected)
        # CPU posterior RNG differs from CUDA; raw prior metrics remain the comparison target.
        results[label]={'device': device, 'decoder_output_layer': decoder_output_layer,
            'historical_rng_matches': args.device == 'cuda', 'historical_l1':historical_l1,'expected_best_l1':expected,'groups':{k:aggregate(v) for k,v in groups.items()},
            'max_prior_posterior_gap':max(r['prior_posterior_max'] for r in all_rows),'positions':len(all_rows)}
        del policy;gc.collect();torch.cuda.empty_cache()
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    (out/'result.json').write_text(json.dumps(results,indent=2,allow_nan=False))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(5,4,figsize=(18,16))
    for ax,i in zip(axes.flat,ids):
        for budget in results:
            rows=[json.loads(l) for l in (out/budget/'metrics.jsonl').read_text().splitlines()];rows=[r for r in rows if r['episode']==i]
            for mode,style in [('prior','-'),('current',':')]:
                ax.plot([r['timestep']/25 for r in rows],[r['modes'][mode]['raw_l1'] for r in rows],style,label=budget+' '+mode)
        ax.set_title(f'episode {i}');ax.set_xlabel('seconds');ax.set_ylabel('raw mixed-unit L1')
    axes.flat[0].legend(fontsize=6);fig.tight_layout();fig.savefig(out/'error_by_time.png');plt.close(fig)
    print('RESULT',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--gpu-uuid');p.add_argument('--output',type=Path,required=True)
    p.add_argument('--max-existing-gpu-mib', type=int, default=9)
    p.add_argument('--max-existing-gpu-utilization', type=int, default=0)
    p.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    p.add_argument('--runs', nargs='+', type=Path, help='training output directories; defaults to final-layer train20/train50')
    add_decoder_argument(p)
    main(p.parse_args())
