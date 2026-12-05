"""Verify decoder1 ImageNet normalization on real train data, without optimizer updates."""
import argparse
from pathlib import Path

from mlpj.pusht.pusht2d.bootstrap import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/pusht/pusht2d/decoder1_imagenetnorm_20k_v1.json')
    parser.add_argument('--baseline', default='configs/pusht/pusht2d/baseline20k_v1.json')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    out = prepare(args.output)
    (out / 'check_source.py').write_bytes(Path(__file__).read_bytes())
    try:
        run(args, out)
    except Exception:
        import traceback
        (out / 'error.txt').write_text(traceback.format_exc())
        raise


def run(args, out):
    import gc
    import numpy as np
    import torch
    from torchvision.models import ResNet18_Weights
    from mlpj.pusht.pusht2d.data import SplitData, read_json, write_json, sha256
    from mlpj.pusht.pusht2d.runtime import configure, make_model, freeze

    cfg, baseline = read_json(args.config), read_json(args.baseline)
    differences = sorted(k for k in set(cfg) | set(baseline) if cfg.get(k) != baseline.get(k))
    assert differences == ['image_normalization', 'scope', 'stats'], differences
    policy = read_json(cfg['policy_config'])
    assert policy['n_decoder_layers'] == 1
    assert policy['pretrained_backbone_weights'] == 'ResNet18_Weights.IMAGENET1K_V1'
    new_stats, old_stats = read_json(cfg['stats']), read_json(baseline['stats'])
    assert new_stats['derived_from']['sha256'] == sha256(baseline['stats'])
    for key in ('revision', 'split_sha256'):
        assert new_stats[key] == old_stats[key]
    for key in ('observation.state', 'action'):
        assert new_stats['stats'][key] == old_stats['stats'][key]
    image_stats = new_stats['stats']['observation.image']
    assert 'count_pixels' not in image_stats
    transforms = ResNet18_Weights.IMAGENET1K_V1.transforms()
    assert np.array_equal(np.array(image_stats['mean']).reshape(3), transforms.mean)
    assert np.array_equal(np.array(image_stats['std']).reshape(3), transforms.std)

    configure(cfg['seed'])
    data = SplitData(cfg, 'train')
    freeze(out, cfg, data)
    # signature() intentionally only covers the original top-level checks. Archive
    # this nested check separately, leaving existing checkpoints' signatures valid.
    write_json(out / 'check_provenance.json', {
        'script_sha256': sha256(__file__), 'config_sha256': sha256(args.config),
        'baseline_config_sha256': sha256(args.baseline),
        'normalization_stats_sha256': sha256(cfg['stats']),
        'baseline_stats_sha256': sha256(baseline['stats']),
    })
    model = make_model(cfg, data.stats)
    weights_path = Path(torch.hub.get_dir()) / 'checkpoints' / cfg['backbone_file']
    reference = torch.load(weights_path, map_location='cpu', weights_only=True)
    backbone_state = model.model.backbone.state_dict()
    assert all(torch.equal(v.cpu(), reference[k]) for k, v in backbone_state.items())
    backbone_keys_checked = len(backbone_state)
    del reference, backbone_state

    # Same seed / same architecture: all actual network weights must be identical.
    configure(cfg['seed'])
    old_tensors = {k: {n: torch.tensor(v[n], dtype=torch.float32) for n in ('mean', 'std')}
                   for k, v in old_stats['stats'].items()}
    baseline_model = make_model(baseline, old_tensors)
    assert all(torch.equal(v, baseline_model.model.state_dict()[k])
               for k, v in model.model.state_dict().items())
    del baseline_model
    gc.collect()
    torch.cuda.empty_cache()
    configure(cfg['seed'])

    # Include an episode tail explicitly to exercise the same padding path.
    indices = np.random.default_rng(cfg['seed']).integers(len(data), size=cfg['batch_size'])
    first_episode = data.ids[0]
    indices[-1] = data.table.index((first_episode, len(data.episodes[first_episode][2]) - 1))
    batch = data.batch(indices)
    assert batch['observation.image'].shape == (64, 3, 96, 96)
    assert batch['action_is_pad'][-1, 0].item() is False
    assert batch['action_is_pad'][-1, 1:].all()
    source_images = np.stack([data.episodes[data.table[i][0]][0][data.table[i][1]] for i in indices])
    raw = torch.from_numpy(source_images).permute(0, 3, 1, 2).cuda().float() / 255
    torch.testing.assert_close(batch['observation.image'], raw, rtol=0, atol=0)
    mean = torch.tensor(transforms.mean, device='cuda').reshape(1, 3, 1, 1)
    std = torch.tensor(transforms.std, device='cuda').reshape(1, 3, 1, 1)
    expected = (raw - mean) / (std + 1e-8)
    normalized = model.normalize_inputs(batch)
    torch.testing.assert_close(normalized['observation.image'], expected, rtol=0, atol=0)
    for key in ('observation.state',):
        expected_state = (batch[key] - old_tensors[key]['mean'].cuda()) / (old_tensors[key]['std'].cuda() + 1e-8)
        torch.testing.assert_close(normalized[key], expected_state, rtol=0, atol=0)
    targets = model.normalize_targets({'action': batch['action']})['action']
    expected_targets = (batch['action'] - old_tensors['action']['mean'].cuda()) / (old_tensors['action']['std'].cuda() + 1e-8)
    torch.testing.assert_close(targets, expected_targets, rtol=0, atol=0)
    inverted = model.unnormalize_outputs({'action': targets})['action']
    torch.testing.assert_close(inverted, batch['action'], rtol=0, atol=1e-4)

    seen = []
    def capture(module, inputs):
        seen.append(inputs[0].detach().clone())
    handle = model.model.backbone.register_forward_pre_hook(capture)
    torch.cuda.reset_peak_memory_stats()
    model.train()
    loss, components = model(batch)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(g.abs().max() > 0 for g in grads)
    assert len(seen) == 1
    torch.testing.assert_close(seen[0], expected, rtol=0, atol=0)
    seen.clear()
    observation = {k: batch[k][:2] for k in ('observation.image', 'observation.state')}
    chunk = model.predict_action_chunk(observation)
    assert chunk.shape == (2, 100, 2) and torch.isfinite(chunk).all()
    assert len(seen) == 1
    torch.testing.assert_close(seen[0], expected[:2], rtol=0, atol=0)
    seen.clear()
    model.reset()
    action = model.select_action(observation)
    assert action.shape == (2, 2) and torch.isfinite(action).all()
    torch.testing.assert_close(action, chunk[:, 0], rtol=0, atol=0)
    assert len(seen) == 1
    torch.testing.assert_close(seen[0], expected[:2], rtol=0, atol=0)
    handle.remove()
    torch.testing.assert_close(batch['observation.image'], raw, rtol=0, atol=0)
    torch.cuda.synchronize()
    result = {
        'status': 'passed', 'scope': 'real-data forward/backward/inference; no optimizer update or formal training',
        'config_differences': differences, 'n_decoder_layers': policy['n_decoder_layers'],
        'train_frames': len(data), 'batch_size': cfg['batch_size'],
        'positions': [data.table[i] for i in indices],
        'image_mean': transforms.mean, 'image_std': transforms.std,
        'state_action_statistics_unchanged': True, 'source_images_converted_once': True,
        'backbone_input_exactly_matches_single_imagenet_normalization': True,
        'same_initial_model_weights_as_baseline': True, 'pretrained_backbone_keys_checked': backbone_keys_checked,
        'loss': float(loss.detach()), 'loss_components': components, 'all_gradients_finite': True,
        'prediction_shape': list(chunk.shape), 'action_shape': list(action.shape),
        'optimizer_updates': 0, 'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
        'formal_training_started': False,
    }
    write_json(out / 'result.json', result)
    print({k: v for k, v in result.items() if k != 'positions'})


if __name__ == '__main__':
    main()
