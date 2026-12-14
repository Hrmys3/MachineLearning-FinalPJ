"""Audit temporal queries and decoder states with fixed z=0, without training."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys

from mlpj.pusht.decoder import add_decoder_argument, audit_layer, configure_decoder

ROOT = Path(__file__).resolve().parents[3]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def main(args):
    out = args.output.resolve()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_uuid
    os.environ['ACT_ACTION_DIM'] = '14'
    up = ROOT/'third_party/pusht/RoboDojo/XPolicyLab'
    sys.path[:0] = [str(ROOT/'src'), str(up/'policy/ACT'), str(up)]
    import yaml
    run = args.run_dir.resolve()
    frozen = yaml.safe_load((run/'parameters.yaml').read_text())
    decoder_output_layer = audit_layer(run, frozen, args.decoder_output_layer)

    import numpy as np
    import torch
    from detr.act_policy import ACTPolicy
    from mlpj.pusht.act_data import load_joint_episodes
    from mlpj.pusht.act_dataset import PushTACTDataset
    out.mkdir(parents=True, exist_ok=False)
    assert all(i in frozen['train_episode_ids'] for i in (79,93))
    base = ROOT/'data/pusht/robodojo_demos/1127bda94f17/data/RoboDojo/push_T/arx_x5/data'
    paths = [Path(__file__), run/'parameters.yaml', run/'dataset_stats.pkl',run/'policy_best.ckpt',
             up/'policy/ACT/detr/models/transformer.py',up/'policy/ACT/detr/models/detr_vae.py',
             ROOT/'src/mlpj/pusht/act_data.py',ROOT/'src/mlpj/pusht/act_dataset.py',
             ROOT/'src/mlpj/pusht/decoder.py',
             *(base/f'episode_{i:07d}.hdf5' for i in (79,93))]
    record = {'sha256':{str(p.relative_to(ROOT)):sha(p) for p in paths},'seed':0,'timestep':0,
              'decoder_output_layer':decoder_output_layer,
              'gpu_uuid':args.gpu_uuid,'samples':{},'scope':'query interventions, z=0, train50 best'}
    shutil.copy2(__file__,out/'audit_act_queries.py')
    with (run/'dataset_stats.pkl').open('rb') as f:stats=pickle.load(f)
    ds = PushTACTDataset(base,load_joint_episodes(base,[79,93]),[79,93],stats,50)
    before=subprocess.check_output(['nvidia-smi','-i',args.gpu_uuid,'--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    (out/'gpu-before.txt').write_text(before)
    u,m,v=[x.strip() for x in before.strip().split(',')]
    if u!=args.gpu_uuid or int(m)>=10 or int(v)!=0:raise RuntimeError('GPU not idle: '+before)
    torch.set_num_threads(4);torch.manual_seed(0)
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    cfg=dict(frozen['model'])
    policy=ACTPolicy(cfg,model_cfg=type('Config',(),cfg)()).cuda().eval()
    loaded=policy.load_state_dict(torch.load(run/'policy_best.ckpt',map_location='cuda:0',weights_only=True))
    record['load_state_dict']=str(loaded)
    net=policy.model
    configure_decoder(net, decoder_output_layer)
    original=net.query_embed.weight.detach().clone()
    q=original.cpu().numpy()
    distance=np.linalg.norm(q[:,None]-q[None,:],axis=-1);distance[np.eye(50,dtype=bool)]=np.inf
    record['query']={'shape':list(q.shape),'requires_grad':net.query_embed.weight.requires_grad,
                     'min_pair_distance':float(distance.min()),'unique_rows':len(np.unique(q,axis=0)),
                     'mean_temporal_std':float(q.std(0).mean())}
    def variation(x):
        return {'mean_temporal_std':float(x.std(0).mean()),'max_time_range':float(np.ptp(x,axis=0).max()),
                'first_last_l2':float(np.linalg.norm(x[-1]-x[0]))}
    for eid in (79,93):
        im,qp,a,mask=ds.get_at(eid,0)
        target_norm=a.numpy();target=target_norm*stats['action_std']+stats['action_mean']
        tensors={'query_original':q,'target':target,'target_normalized':target_norm,'image':im.numpy(),'qpos':qp.numpy(),'is_pad':mask.numpy()}
        summary={};all_outputs={}
        for mode in ('original','reverse','repeat','original_repeat'):
            selected=original.flip(0) if mode=='reverse' else original[:1].repeat(50,1) if mode=='repeat' else original
            states={};checks={'query_at_layers':0}
            def query_override(_module,inputs):
                return (*inputs[:2],selected,*inputs[3:])
            def verify(_module,inputs,kwargs):
                actual=kwargs['query_pos']
                assert torch.equal(actual[:,0],selected)
                checks['query_at_layers']+=1
            def capture(index):
                def hook(_module,_inputs,y):states[f'layer_{index}']=y[:,0].detach().cpu().numpy()
                return hook
            def head_input(_module,inputs):states['head_input']=inputs[0][0].detach().cpu().numpy()
            handles=[net.transformer.register_forward_pre_hook(query_override),net.action_head.register_forward_pre_hook(head_input)]
            for i,layer in enumerate(net.transformer.decoder.layers):
                handles.extend([layer.register_forward_pre_hook(verify,with_kwargs=True),layer.register_forward_hook(capture(i))])
            try:
                with torch.no_grad():pred=policy(qp[None].cuda(),im[None].cuda())[0].cpu().numpy()
            finally:
                for h in handles:h.remove()
            raw=pred*stats['action_std']+stats['action_mean']
            tensors.update({f'{mode}_{k}':v for k,v in states.items()});tensors[f'{mode}_normalized']=pred;tensors[f'{mode}_raw']=raw
            all_outputs[mode]=raw
            summary[mode]={'query_checks':checks,'hidden':{k:variation(v) for k,v in states.items()},
                'action_variation':variation(raw),'raw_l1':float(np.abs(raw-target).mean()),
                'normalized_l1':float(np.abs(pred-target_norm).mean()),
                'raw_l1_by_dim':np.abs(raw-target).mean(0).tolist(),
                'normalized_l1_by_dim':np.abs(pred-target_norm).mean(0).tolist(),
                'temporal_error_by_dim':np.abs(np.diff(raw,axis=0)-np.diff(target,axis=0)).mean(0).tolist()}
        assert torch.equal(net.query_embed.weight,original)
        summary['repeat_max_abs']=float(np.abs(all_outputs['original']-all_outputs['original_repeat']).max())
        summary['reverse_aligned_max_abs']=float(np.abs(all_outputs['original']-all_outputs['reverse'][::-1]).max())
        summary['repeat_query_output_max_time_range']=float(np.ptp(all_outputs['repeat'],axis=0).max())
        summary['target_variation']=variation(target)
        record['samples'][str(eid)]=summary
        np.savez_compressed(out/f'episode_{eid:07d}.npz',**tensors)
        print('DONE',eid,'repeat',summary['repeat_max_abs'],'reverse_aligned',summary['reverse_aligned_max_abs'],flush=True)
    (out/'result.json').write_text(json.dumps(record,indent=2)+'\n')
    print('RESULT',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    add_decoder_argument(p)
    p.add_argument('--gpu-uuid',required=True)
    p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
