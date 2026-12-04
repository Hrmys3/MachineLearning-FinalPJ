"""Trusted local training state for staged ACT runs (not deployment weights)."""
import os
import random
from pathlib import Path

import numpy as np
import torch


def save_training_state(path, policy, optimizer, rng, update, best_l1, best_update):
    """Write atomically without consuming any training RNG draws."""
    path = Path(path)
    state = dict(format_version=1, model=policy.state_dict(), optimizer=optimizer.state_dict(),
                 sampler_rng=rng.bit_generator.state, numpy_rng=np.random.get_state(),
                 python_rng=random.getstate(), torch_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None,
                 update=update, best_l1=best_l1, best_update=best_update)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(state, temporary)
    os.replace(temporary, path)


def restore_training_state(path, policy, optimizer, rng):
    """Load only a trusted state produced by this project, after configuration checks."""
    state = torch.load(path, map_location='cpu', weights_only=False)
    if state['format_version'] != 1:
        raise ValueError('unsupported training state format')
    policy.load_state_dict(state['model'], strict=True)
    optimizer.load_state_dict(state['optimizer'])
    rng.bit_generator.state = state['sampler_rng']
    np.random.set_state(state['numpy_rng'])
    random.setstate(state['python_rng'])
    torch.set_rng_state(state['torch_rng'])
    if state['cuda_rng'] is not None:
        if not torch.cuda.is_initialized():
            raise RuntimeError('CUDA training state requires initialized CUDA')
        torch.cuda.set_rng_state_all(state['cuda_rng'])
    return state['update'], state['best_l1'], state['best_update']
