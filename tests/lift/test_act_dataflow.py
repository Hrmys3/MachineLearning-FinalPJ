"""张量统计与注意力观测不修改原前向或随机状态。"""
import json
from pathlib import Path
import tempfile
import unittest
import torch
from mlpj.lift.tools.inspect_act_dataflow import stats,TensorTrace


class DataflowTests(unittest.TestCase):
    def test_summary_handles_masks_and_nonfinite(self):
        result=stats(torch.tensor([1.,float('-inf'),float('nan')]))
        self.assertEqual(result['nonfinite'],2)
        self.assertEqual(result['mean'],1.)
        self.assertEqual(result['first_values'],[1.,None,None])
        json.dumps(result,allow_nan=False)

    def test_attention_hooks_preserve_output_and_rng(self):
        torch.manual_seed(5)
        module=torch.nn.MultiheadAttention(8,2,dropout=0).eval()
        q=torch.randn(3,1,8);mask=torch.tensor([[False,False,True]])
        baseline=module(q,q,q,key_padding_mask=mask)
        rng=torch.get_rng_state().clone()
        with tempfile.TemporaryDirectory() as directory:
            tracer=TensorTrace(module,Path(directory));tracer.begin('test')
            output=module(q,q,q,key_padding_mask=mask)
            tracer.close()
            torch.testing.assert_close(output[0],baseline[0],rtol=0,atol=0)
            torch.testing.assert_close(torch.get_rng_state(),rng,rtol=0,atol=0)
            rows=[json.loads(l) for l in (Path(directory)/'activations.jsonl').read_text().splitlines()]
            self.assertTrue(any(r['name'].endswith('.Q') and r['shape']==[1,2,3,4] for r in rows))
            self.assertTrue(any('softmax_before_dropout' in r['name'] for r in rows))
