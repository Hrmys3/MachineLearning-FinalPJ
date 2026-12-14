"""Residual labels must preserve absolute targets and ignore padding/held-out data."""
import numpy as np
import pytest
from mlpj.pusht.residual_data import ResidualDataset, residual_stats


def test_train_only_stats_and_roundtrip(monkeypatch):
    q = np.arange(70, dtype=np.float32).reshape(5, 14) / 10
    a = q + .2
    episodes = {0: (q, a), 1: (q, a + 1000)}
    stats = residual_stats(episodes, [0], horizon=3)
    expected = np.concatenate([a[t:t + 3] - q[t] for t in range(5)])
    np.testing.assert_allclose(stats['action_mean'], expected.mean(0), atol=1e-6)
    np.testing.assert_allclose(stats['action_std'], expected.std(0, ddof=1), atol=1e-6)
    monkeypatch.setattr('mlpj.pusht.residual_data.load_rgb_observation',
                        lambda *args: np.zeros((3, 3, 4, 4), dtype=np.float32))
    dataset = ResidualDataset('.', episodes, [0], stats, horizon=3)
    for t in (0, 3, 4):
        _, _, target, mask = dataset.get_at(0, t)
        decoded = target.numpy() * stats['action_std'] + stats['action_mean'] + q[t]
        np.testing.assert_allclose(decoded[~mask.numpy()], a[t:t + 3], atol=1e-6)
        assert (target.numpy()[mask.numpy()] == 0).all()
    with pytest.raises(KeyError):
        dataset.get_at(1, 0)
    with pytest.raises(ValueError):
        dataset.get_at(0, 5)
