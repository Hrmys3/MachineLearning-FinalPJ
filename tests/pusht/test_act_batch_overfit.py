"""CPU integration coverage for the fixed-batch comparison loop."""
import argparse
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch import nn
from tests.pusht.test_act_decoder_output import TinyBackbone
from detr.act_policy import ACTPolicy
from detr.models.detr_vae import DETRVAE
from detr.models.transformer import Transformer, TransformerEncoder, TransformerEncoderLayer

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('overfit_entry',ROOT/'scripts/pusht/train/overfit_act_batch.py')
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)


class BatchOverfitTest(unittest.TestCase):
    def test_paired_loop_and_layer_gradients(self):
        torch.set_num_threads(2)
        torch.manual_seed(7)
        initial = None
        results = {}
        hashes = []
        args = argparse.Namespace(seed=0,updates=2,eval_every=1,log_every=1)
        batch = [torch.randn(1,1,3,2,2),torch.randn(1,14),torch.randn(1,5,14),
                 torch.tensor([[False,False,False,True,True]])]
        stats = {'action_std':np.ones(14),'action_mean':np.zeros(14)}
        with tempfile.TemporaryDirectory() as directory:
            for name,index in [('first',0),('final',-1)]:
                net = DETRVAE([TinyBackbone()],Transformer(d_model=16,nhead=4,
                    num_encoder_layers=1,num_decoder_layers=7,dim_feedforward=32,
                    dropout=0,return_intermediate_dec=True),
                    TransformerEncoder(TransformerEncoderLayer(16,4,32,0),1),14,5,['camera'])
                policy = ACTPolicy.__new__(ACTPolicy)
                nn.Module.__init__(policy)
                policy.model=net;policy.kl_weight=10
                policy.optimizer=torch.optim.AdamW(policy.parameters(),lr=1e-5)
                if initial is None:
                    initial={n:p.clone() for n,p in policy.state_dict().items()}
                else:
                    policy.load_state_dict(initial)
                hashes.append(entry.state_digest(policy.state_dict()))
                out=Path(directory)/name;out.mkdir()
                with entry.select_layer(policy,index):
                    results[name]=entry.run_variant(policy,batch,args,out,stats)
                self.assertEqual(len(net.transformer._forward_hooks),0)
                self.assertTrue((out/'policy_last.ckpt').is_file())
                self.assertTrue((out/'trajectories.npz').is_file())
                train=[r for r in results[name] if r['kind']=='train']
                for row in train:
                    norms=[g['norm'] for g in row['decoder_gradients']]
                    self.assertGreater(norms[0],0)
                    if name=='first':
                        self.assertEqual(norms[1:],[0]*6)
                    else:
                        self.assertTrue(all(n>0 for n in norms))
            self.assertEqual(*hashes)
            entry.plot_comparison(Path(directory),results)
            self.assertTrue((Path(directory)/'comparison.png').is_file())


if __name__=='__main__':
    unittest.main()
