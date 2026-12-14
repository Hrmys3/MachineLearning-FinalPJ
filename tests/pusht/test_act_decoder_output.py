"""CPU regression for the actual Push-T DETRVAE layer selection, without weights."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'third_party/pusht/RoboDojo/XPolicyLab/policy/ACT'))

import torch
from torch import nn
from detr.models.detr_vae import DETRVAE
from detr.models.transformer import Transformer, TransformerEncoder, TransformerEncoderLayer


class TinyBackbone(nn.Module):
    num_channels = 3

    def forward(self, image):
        return [image], [image.new_zeros(1, 16, *image.shape[-2:])]


class DecoderOutputTest(unittest.TestCase):
    def test_final_layer_and_all_layer_gradients(self):
        torch.set_num_threads(2)
        for vision in (True,):
            for intermediate in (True, False):
                with self.subTest(vision=vision, intermediate=intermediate):
                    torch.manual_seed(7)
                    transformer = Transformer(d_model=16, nhead=4, num_encoder_layers=1,
                        num_decoder_layers=7, dim_feedforward=32, dropout=0,
                        return_intermediate_dec=intermediate)
                    encoder = TransformerEncoder(TransformerEncoderLayer(16,4,32,0),1)
                    model = DETRVAE([TinyBackbone()] if vision else None,
                        transformer, encoder, 14, 5, ['camera']).eval()
                    captured = {}
                    def transformer_hook(_module, _inputs, output):
                        captured['layers'] = output
                    def head_hook(_module, inputs):
                        captured['head'] = inputs[0]
                    transformer.register_forward_hook(transformer_hook)
                    model.action_head.register_forward_pre_hook(head_hook)
                    qpos = torch.randn(1,14)
                    actions = torch.randn(1,5,14)
                    prediction, _, _ = model(qpos,torch.randn(1,1,3,2,2),
                        torch.randn(1,7), actions, torch.zeros(1,5,dtype=torch.bool))
                    self.assertEqual(tuple(prediction.shape),(1,5,14))
                    torch.testing.assert_close(captured['head'],captured['layers'][-1],rtol=0,atol=0)
                    (prediction-actions).abs().mean().backward()
                    for layer in transformer.decoder.layers:
                        grads = [p.grad for p in layer.parameters()]
                        self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))
                        self.assertGreater(sum(float(g.square().sum()) for g in grads),0)


if __name__ == '__main__':
    unittest.main()


def test_actual_sine_position_encoding_batch8():
    from detr.models.position_encoding import PositionEmbeddingSine
    torch.set_num_threads(2)
    x = torch.randn(8, 16, 2, 2)
    pos = PositionEmbeddingSine(8, normalize=True)(x)
    assert tuple(pos.shape) == (1, 16, 2, 2)
    transformer = Transformer(d_model=16, nhead=4, num_encoder_layers=1,
                              num_decoder_layers=7, dim_feedforward=32,
                              dropout=0, return_intermediate_dec=True)
    result = transformer(x, None, torch.randn(50, 16), pos,
                         torch.randn(8, 16), torch.randn(8, 16), torch.randn(2, 16))
    assert tuple(result.shape) == (7, 8, 50, 16)
    result[-1].square().mean().backward()
    for layer in transformer.decoder.layers:
        assert any(p.grad is not None and p.grad.abs().max() > 0 for p in layer.parameters())
