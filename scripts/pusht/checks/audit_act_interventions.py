"""Fixed train50 latent interventions, active units and action distribution audit."""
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


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def main(args):
    out = args.output.resolve()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_uuid
    os.environ['ACT_ACTION_DIM'] = '14'
    up = ROOT / 'third_party/pusht/RoboDojo/XPolicyLab'
    sys.path[:0] = [str(ROOT / 'src'), str(up / 'policy/ACT'), str(up)]
    import yaml
    run = args.run_dir.resolve()
    frozen = yaml.safe_load((run / 'parameters.yaml').read_text())
    decoder_output_layer = audit_layer(run, frozen, args.decoder_output_layer)

    import numpy as np
    import torch
    from torchvision.transforms import Normalize
    from detr.act_policy import ACTPolicy
    from mlpj.pusht.act_data import load_joint_episodes, slice_action_chunk
    from mlpj.pusht.act_dataset import PushTACTDataset

    out.mkdir(parents=True, exist_ok=False)
    ids = frozen['train_episode_ids']
    base = ROOT / 'data/pusht/robodojo_demos/1127bda94f17/data/RoboDojo/push_T/arx_x5/data'
    episodes = load_joint_episodes(base, ids)
    with (run / 'dataset_stats.pkl').open('rb') as f:
        stats = pickle.load(f)
    shutil.copy2(__file__, out / Path(__file__).name)
    source_paths = [run / 'parameters.yaml', run / 'dataset_stats.pkl', run / 'policy_best.ckpt',
                    ROOT / 'src/mlpj/pusht/decoder.py',
                    up / 'policy/ACT/detr/models/detr_vae.py', up / 'policy/ACT/detr/models/transformer.py']
    record = {'seed': 0, 'sha256': {str(p.relative_to(ROOT)): sha(p) for p in source_paths},
              'decoder_output_layer': decoder_output_layer,
              'data_sha256': {str(i): sha(base / f'episode_{i:07d}.hdf5') for i in ids},
              'train_ids': ids, 'joint_order': ['left_arm_1..6', 'left_gripper', 'right_arm_1..6', 'right_gripper']}
    all_actions = np.concatenate([episodes[i][1] for i in ids])
    differences = np.concatenate([np.diff(episodes[i][1], axis=0) for i in ids])
    median = np.median(all_actions, axis=0)
    thresholds = (1e-4, 1e-3, 1e-2)
    record['distribution'] = {'frames': len(all_actions), 'mean': all_actions.mean(0).tolist(),
        'std': all_actions.std(0).tolist(), 'delta_std': differences.std(0).tolist(),
        'stationary_definition': 'abs(action[t+1]-action[t]) <= threshold; arms rad, grippers normalized',
        'stationary_fraction': {str(t): (np.abs(differences) <= t).mean(0).tolist() for t in thresholds},
        'episode_range': {str(i): np.ptp(episodes[i][1], axis=0).tolist() for i in ids}}
    blocks = []
    for i in ids:
        a = episodes[i][1]
        for t in range(0, len(a), 50):
            chunk = a[t:t+50]
            if len(chunk) >= 2:
                blocks.append({'episode': i, 't': t, 'count': len(chunk), 'range': np.ptp(chunk, axis=0).tolist(),
                               'mean_abs_delta': np.abs(np.diff(chunk, axis=0)).mean(0).tolist()})
    record['distribution']['blocks'] = blocks
    gpu = subprocess.check_output(['nvidia-smi', '-i', args.gpu_uuid, '--query-gpu=uuid,memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
    (out / 'gpu-before.txt').write_text(gpu)
    u, m, v = [s.strip() for s in gpu.strip().split(',')]
    if u != args.gpu_uuid or int(m) >= 10 or int(v) != 0:
        raise RuntimeError('GPU not idle: ' + gpu)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = dict(frozen['model'])
    policy = ACTPolicy(cfg, model_cfg=type('Config', (), cfg)()).cuda().eval()
    policy.load_state_dict(torch.load(run / 'policy_best.ckpt', map_location='cuda:0', weights_only=True))
    net = policy.model
    configure_decoder(net, decoder_output_layer)
    norm = Normalize([.485,.456,.406],[.229,.224,.225])

    def encode(q, a, mask):
        # Mirrors DETRVAE.forward's action encoder; no image or decoder is needed for AU.
        x = torch.cat([net.cls_embed.weight.unsqueeze(0), net.encoder_joint_proj(q).unsqueeze(1), net.encoder_action_proj(a)], 1).permute(1,0,2)
        pad = torch.cat([torch.zeros((1,2),dtype=torch.bool,device='cuda'), mask], 1)
        h = net.encoder(x, pos=net.pos_table.permute(1,0,2), src_key_padding_mask=pad)[0]
        return net.latent_proj(h).chunk(2, dim=-1)

    positions, mus, logvars = [], [], []
    with torch.no_grad():
        for i in ids:
            for t in (0, len(episodes[i][0])//2, len(episodes[i][0])-1):
                a, mask = slice_action_chunk(episodes[i][1], t, 50)
                q = (episodes[i][0][t]-stats['qpos_mean'])/stats['qpos_std']
                a = (a-stats['action_mean'])/stats['action_std']
                a[mask] = 0
                mu, lv = encode(torch.tensor(q,dtype=torch.float32,device='cuda')[None], torch.tensor(a,dtype=torch.float32,device='cuda')[None], torch.tensor(mask,device='cuda')[None])
                mus.append(mu.cpu().numpy()[0]);logvars.append(lv.cpu().numpy()[0]);positions.append((i,t))
    mus = np.array(mus); logvars = np.array(logvars)
    np.savez_compressed(out/'active_units.npz', mu=mus, logvar=logvars, positions=positions)
    def au(x):
        var = x.var(0,ddof=1)
        return {'variance': var.tolist(), 'counts': {str(t): int((var>t).sum()) for t in (1e-2,1e-3,1e-4)}, 'samples':len(x)}
    record['active_units'] = {'all_positions':au(mus), 'first_frames':au(mus[::3]), 'positions':positions}
    ds = PushTACTDataset(base, episodes, [79,93], stats,50)
    record['interventions'] = {}
    for eid in (79,93):
        im,q,a,mask = ds.get_at(eid,0)
        target = a.numpy()*stats['action_std']+stats['action_mean']
        current = q.numpy()*stats['qpos_std']+stats['qpos_mean']
        with torch.no_grad():
            mu, lv = encode(q[None].cuda(),a[None].cuda(),mask[None].cuda())
        sigma = (lv/2).exp(); zero=torch.zeros_like(mu)
        zs = {'zero':zero,'mu':mu,'plus_3sigma':mu+3*sigma,'minus_3sigma':mu-3*sigma,'normal':torch.randn_like(mu)}
        for c in (1.,3.):
            for j in range(32):
                for sign in (-1,1):
                    z=zero.clone();z[0,j]=sign*c;zs[f'dim{j}_{sign*c:g}']=z
        chosen={'z':zero};captured={}
        def inject(_m,_x):return (chosen['z'],)
        def projection(_m,_x,y):captured['projected']=y.detach()
        def decoder(_m,x):
            if not torch.equal(x[4],captured['projected']):raise AssertionError('latent projection not passed to transformer')
        hooks=[net.latent_out_proj.register_forward_pre_hook(inject),net.latent_out_proj.register_forward_hook(projection),net.transformer.register_forward_pre_hook(decoder)]
        arrays={};summaries={}
        try:
            with torch.no_grad():
                for name,z in zs.items():
                    chosen['z']=z
                    pred=net(q[None].cuda(),norm(im[None].cuda()),None)[0][0].cpu().numpy()*stats['action_std']+stats['action_mean']
                    arrays[name]=pred
        finally:
            for h in hooks:h.remove()
        groups={'all':list(range(14)),'left_q2':[1],'left_arm':list(range(6)),'right_arm':list(range(7,13))}
        for name,pred in arrays.items():
            dz=float(torch.linalg.vector_norm(zs[name]-zero))
            delta=pred-arrays['zero']
            summaries[name]={'max_abs_gap':float(np.abs(delta).max()), 'sensitivity':{g:float(np.linalg.norm(delta[:,idx]))/(dz+1e-12) for g,idx in groups.items()}}
        def errors(pred):return {'l1_by_dim':np.abs(pred-target).mean(0).tolist(),'temporal_error_by_dim':np.abs(np.diff(pred,axis=0)-np.diff(target,axis=0)).mean(0).tolist(),'l1':float(np.abs(pred-target).mean()),'left_q2_range':float(np.ptp(pred[:,1]))}
        baselines={'current_repeat':np.tile(current,(50,1)), 'train_median_repeat':np.tile(median,(50,1))}
        np.savez_compressed(out/f'intervention_{eid}.npz',target=target,**arrays,**baselines,encoder_mu=mu.cpu().numpy(),encoder_logvar=lv.cpu().numpy(),z=np.stack([z.cpu().numpy()[0] for z in zs.values()]),names=np.array(list(zs)))
        record['interventions'][str(eid)]={'path_verified':True,'input_image_sha256':hashlib.sha256(im.numpy().tobytes()).hexdigest(),'input_qpos_sha256':hashlib.sha256(q.numpy().tobytes()).hexdigest(),'effects':summaries,'errors':{name:errors(pred) for name,pred in {**arrays,**baselines}.items()}}
        print('INTERVENTION_DONE',eid,flush=True)
    (out/'result.json').write_text(json.dumps(record,indent=2)+'\n')
    print('RESULT',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    add_decoder_argument(p)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gpu-uuid',required=True)
    main(p.parse_args())
