"""CPU regression for the actual Push-T DETRVAE layer selection, without weights."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'third_party/pusht/RoboDojo/XPolicyLab/policy/ACT'))

import torch
from torch import nn
from mlpj.pusht.decoder import configure_decoder
from detr.models.detr_vae import DETRVAE
from detr.models.transformer import Transformer, TransformerEncoder, TransformerEncoderLayer


class TinyBackbone(nn.Module):
    num_channels = 3

    def forward(self, image):
        return [image], [image.new_zeros(1, 16, *image.shape[-2:])]


class DecoderOutputTest(unittest.TestCase):
    def test_selection_and_gradients(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        for selected in (0, -1):
            for intermediate in (True, False):
                with self.subTest(selected=selected, intermediate=intermediate):
                    torch.manual_seed(7)
                    transformer = Transformer(d_model=16, nhead=4, num_encoder_layers=1,
                        num_decoder_layers=7, dim_feedforward=32, dropout=0,
                        return_intermediate_dec=intermediate)
                    encoder = TransformerEncoder(TransformerEncoderLayer(16, 4, 32, 0), 1)
                    model = DETRVAE([TinyBackbone()], transformer, encoder, 14, 5, ['camera']).eval()
                    if selected == 0 and not intermediate:
                        with self.assertRaisesRegex(ValueError, "intermediate"):
                            configure_decoder(model, selected)
                        continue
                    layers = []
                    transformer.register_forward_hook(lambda m, x, out: layers.append(out))
                    keys = set(model.state_dict())
                    configure_decoder(model, selected)
                    configure_decoder(model, selected)
                    self.assertEqual(set(model.state_dict()), keys)
                    with self.assertRaisesRegex(ValueError, "already configured"):
                        configure_decoder(model, -1 - selected)
                    actions = torch.randn(2, 5, 14)
                    prediction, pad, _ = model(torch.randn(2, 14), torch.randn(2, 1, 3, 2, 2),
                        torch.randn(2, 7), actions, torch.zeros(2, 5, dtype=torch.bool))
                    self.assertEqual(tuple(prediction.shape), (2, 5, 14))
                    self.assertEqual(tuple(layers[0].shape), (7 if intermediate else 1, 2, 5, 16))
                    torch.testing.assert_close(prediction, model.action_head(layers[0][selected]), rtol=0, atol=0)
                    torch.testing.assert_close(pad, model.is_pad_head(layers[0][selected]), rtol=0, atol=0)
                    (prediction - actions).abs().mean().backward()
                    for i, layer in enumerate(transformer.decoder.layers):
                        grads = [p.grad for p in layer.parameters() if p.grad is not None]
                        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
                        self.assertEqual(sum(float(g.square().sum()) for g in grads) > 0,
                                         selected == -1 or i == 0)
                    with torch.no_grad():
                        pred, _, _ = model(torch.randn(2, 14), torch.randn(2, 1, 3, 2, 2), None)
                    torch.testing.assert_close(pred, model.action_head(layers[-1][selected]), rtol=0, atol=0)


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
