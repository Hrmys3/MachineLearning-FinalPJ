"""Explicit episode-uniform sampling with an optional early-observation mixture."""


def sample_positions(rng, episode_ids, episodes, batch_size, early_probability=0.0, early_frames=10):
    if not 0 <= early_probability <= 1 or early_frames < 1 or batch_size < 1:
        raise ValueError('invalid sampling mixture')
    ids = rng.choice(episode_ids, size=batch_size)
    result = []
    for i in ids:
        length = len(episodes[int(i)][0])
        if early_probability > 0 and rng.random() < early_probability:
            length = min(length, early_frames)
        result.append((int(i), int(rng.integers(length))))
    return result


def sample_training_batch(rng, episode_ids, episodes, batch_size,
                          early_probability=0.0, early_frames=10, sampling_block_size=None):
    """Group a fixed sampling stream into optimizer batches without changing its draws."""
    block = sampling_block_size or batch_size
    if block < 1 or batch_size < 1 or batch_size % block:
        raise ValueError('training batch must be a positive multiple of sampling block size')
    return [position for _ in range(batch_size // block)
            for position in sample_positions(rng, episode_ids, episodes, block,
                                             early_probability, early_frames)]
