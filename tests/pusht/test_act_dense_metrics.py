"""Dense audit weighting and tail handling, CPU only."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np

path=Path(__file__).resolve().parents[2]/'scripts/pusht/checks/audit_act_dense.py'
spec=importlib.util.spec_from_file_location('dense_audit',path)
audit=importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class DenseMetricsTest(unittest.TestCase):
    def test_positions_and_single_frame(self):
        self.assertEqual(audit.positions(51),[0,25,50])
        self.assertIsNone(audit.measure(np.zeros((1,14)),np.zeros((1,14)),np.ones(14))['temporal_by_dim'])

    def test_episode_and_element_weighting_differ(self):
        rows=[]
        for eid,n,value in [(1,50,1),(2,1,3)]:
            rows.append({'episode':eid,'valid':n,'modes':{'prior':audit.measure(
                np.full((n,14),value),np.zeros((n,14)),np.ones(14))}})
        result=audit.aggregate(rows)['prior']
        self.assertEqual(result['episode_equal_raw_l1'],2)
        self.assertAlmostEqual(result['element_weighted_raw_l1'],53/51)


if __name__=='__main__':
    unittest.main()


def test_historical_validation_batch_padding():
    import torch
    from scripts.pusht.checks.audit_act_dense import historical_validation_l1
    class Data:
        def get_at(self, i, t):
            mask = torch.ones(50, dtype=torch.bool)
            mask[:[50, 1, 17][i]] = False
            return torch.zeros(3, 3, 2, 2), torch.zeros(14), torch.full((50, 14), float(i+1)), mask
    def policy(q, im, a, mask):
        return {'l1': (a * (~mask[..., None])).mean()}
    for batch in (1, 2, 8):
        actual = historical_validation_l1(policy, Data(), [(0, 0), (1, 0), (2, 0)], batch, 'cpu')
        assert abs(actual - 103/68) < 1e-6
