import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from mlpj.pusht.act_checkpoint import restore_training_state, save_training_state


class TrainingStateTests(unittest.TestCase):
    def test_resume_preserves_optimizer_sampler_and_dropout(self):
        torch.manual_seed(17)
        np.random.seed(21)
        random.seed(23)
        rng = np.random.default_rng(29)
        model = torch.nn.Sequential(torch.nn.Linear(3, 5), torch.nn.Dropout(.3), torch.nn.Linear(5, 1))
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)

        def step():
            x = torch.tensor(rng.normal(size=(4, 3)), dtype=torch.float32)
            y = torch.randn(4, 1) + np.random.random() + random.random()
            optimizer.zero_grad()
            loss = (model(x) - y).square().mean()
            loss.backward()
            optimizer.step()
            return loss.detach().clone()

        step()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'state.pt'
            save_training_state(path, model, optimizer, rng, 1, .5, 1)
            expected = [step(), step()]
            weights = {k: v.clone() for k, v in model.state_dict().items()}
            self.assertEqual(restore_training_state(path, model, optimizer, rng), (1, .5, 1))
            actual = [step(), step()]
            for a, b in zip(expected, actual):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            for k, v in model.state_dict().items():
                torch.testing.assert_close(weights[k], v, rtol=0, atol=0)
            self.assertFalse(path.with_suffix('.pt.tmp').exists())


if __name__ == '__main__':
    unittest.main()
