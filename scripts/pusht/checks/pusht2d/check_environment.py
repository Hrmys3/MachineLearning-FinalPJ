"""Validate the pinned 2D environment with synthetic data, without downloads."""
import argparse
import json
import os
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    # Check GPU availability without creating a CUDA context.
    rows = subprocess.check_output([
        'nvidia-smi', '--query-gpu=index,uuid,memory.used,utilization.gpu',
        '--format=csv,noheader,nounits'], text=True)
    free = [r.split(',') for r in rows.splitlines()
            if int(r.split(',')[2]) <= 9 and int(r.split(',')[3]) == 0]
    if not free:
        raise RuntimeError('No idle GPU; no model was initialized')
    gpu = free[0][1].strip()
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu
    os.environ['SDL_VIDEODRIVER'] = 'dummy'
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['WANDB_MODE'] = 'disabled'
    os.environ['OMP_NUM_THREADS'] = '2'
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'gpu-before.csv').write_text(rows)
    import importlib.metadata as metadata
    import numpy as np
    import torch
    import gymnasium as gym
    import gym_pusht  # noqa: F401
    import cv2
    from PIL import Image
    from torchcodec.decoders import VideoDecoder
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    torch.set_num_threads(2)
    torch.manual_seed(1001)
    env = gym.make('gym_pusht/PushT-v0', obs_type='pixels_agent_pos', render_mode='rgb_array')
    obs, _ = env.reset(seed=800000)
    first = {k: v.copy() for k, v in obs.items()}
    reset_obs, _ = env.reset(seed=800000)
    assert all(np.array_equal(first[k], reset_obs[k]) for k in first)
    assert obs['pixels'].shape == (96, 96, 3)
    initial = obs['agent_pos'].copy()
    frames = [obs['pixels']]
    for _ in range(10):
        obs, reward, terminated, truncated, info = env.step(np.array([256., 256.], dtype=np.float32))
        frames.append(obs['pixels'])
        assert np.isfinite(obs['agent_pos']).all() and np.isfinite(reward)
        if terminated or truncated:
            break
    assert not np.allclose(initial, obs['agent_pos'])
    Image.fromarray(frames[-1]).save(args.output / 'environment.png')
    video = args.output / 'environment.mp4'
    proc = subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-f', 'rawvideo',
        '-pix_fmt', 'rgb24', '-s', '96x96', '-r', '10', '-i', 'pipe:0', '-an',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(video)],
        input=np.stack(frames).tobytes(), check=True)
    decoded = VideoDecoder(str(video), device='cpu')
    assert len(decoded) == len(frames) and tuple(decoded[0].shape) == (3, 96, 96)
    assert cv2.imread(str(args.output / 'environment.png')).shape == (96, 96, 3)
    features = {'observation.image': PolicyFeature(type=FeatureType.VISUAL, shape=(3,96,96)),
                'observation.state': PolicyFeature(type=FeatureType.STATE, shape=(2,))}
    outputs = {'action': PolicyFeature(type=FeatureType.ACTION, shape=(2,))}
    cfg = ACTConfig(input_features=features, output_features=outputs, device='cuda',
                    pretrained_backbone_weights=None, chunk_size=100, n_action_steps=16)
    stats = {k: {'mean': torch.zeros((3,1,1) if 'image' in k else (2,)),
                 'std': torch.ones((3,1,1) if 'image' in k else (2,))}
             for k in [*features, 'action']}
    model = ACTPolicy(cfg, dataset_stats=stats).cuda()
    batch = {'observation.image': torch.rand(2,3,96,96,device='cuda'),
             'observation.state': torch.rand(2,2,device='cuda'),
             'action': torch.rand(2,100,2,device='cuda'),
             'action_is_pad': torch.zeros(2,100,device='cuda',dtype=torch.bool)}
    model.train()
    loss, metrics = model(batch)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert any(g.abs().max().item() > 0 for g in grads)
    observation = {k: batch[k] for k in features}
    chunk = model.predict_action_chunk(observation)
    assert chunk.shape == (2,100,2) and torch.isfinite(chunk).all()
    model.reset()
    action = model.select_action(observation)
    assert action.shape == (2,2) and torch.isfinite(action).all()
    cfg.save_pretrained(args.output / 'act_config')
    result = {'scope': 'environment and synthetic ACT computation only; no training or success evaluation',
        'gpu_uuid': gpu, 'gpu_name': torch.cuda.get_device_name(),
        'reset_reproducible': True, 'rgb_shape': list(obs['pixels'].shape),
        'video_frames_decoded': len(decoded), 'act_chunk_shape': list(chunk.shape),
        'act_action_shape': list(action.shape), 'loss': loss.item(), 'loss_components': metrics,
        'finite_gradients': True, 'batch_size': 2, 'pretrained_backbone': False,
        'n_decoder_layers': cfg.n_decoder_layers,
        'peak_allocated_mib': torch.cuda.max_memory_allocated()/1024**2,
        'torch_cuda': torch.version.cuda,
        'versions': {n: metadata.version(n) for n in ['lerobot','torch','torchvision','numpy',
            'gym-pusht','gymnasium','pymunk','pygame','torchcodec','av','datasets','packaging']}}
    (args.output / 'result.json').write_text(json.dumps(result, indent=2)+'\n')
    env.close()
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
