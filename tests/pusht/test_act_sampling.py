import numpy as np
from mlpj.pusht.act_sampling import sample_positions


def test_default_preserves_random_sequence():
    episodes = {3: (np.zeros((100, 14)), None), 7: (np.zeros((50, 14)), None)}
    original = np.random.default_rng(0)
    current = np.random.default_rng(0)
    for _ in range(5):
        ids = original.choice([3, 7], size=8)
        expected = [(int(i), int(original.integers(len(episodes[int(i)][0])))) for i in ids]
        assert sample_positions(current, [3, 7], episodes, 8) == expected


def test_early_branch_respects_episode_boundary():
    episodes = {3: (np.zeros((4, 14)), None), 7: (np.zeros((50, 14)), None)}
    positions = sample_positions(np.random.default_rng(0), [3, 7], episodes, 100, 1, 10)
    assert all(i in (3, 7) and 0 <= t < min(10, len(episodes[i][0])) for i, t in positions)


def test_fixed_sampling_blocks_match_across_optimizer_batch_sizes():
    import numpy as np
    from mlpj.pusht.act_sampling import sample_positions, sample_training_batch
    episodes = {i: (np.zeros((20 + i, 14)), None) for i in range(4)}
    ids = list(episodes)
    r8, r32, old = (np.random.default_rng(19) for _ in range(3))
    a = [p for _ in range(12) for p in sample_training_batch(r8, ids, episodes, 8, .5, 10, 8)]
    b = [p for _ in range(3) for p in sample_training_batch(r32, ids, episodes, 32, .5, 10, 8)]
    c = [p for _ in range(12) for p in sample_positions(old, ids, episodes, 8, .5, 10)]
    assert a == b == c
