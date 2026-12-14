"""真实 ACT Decoder 的 CPU 前反向与权重兼容性，不加载示范或下载预训练权重。"""
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
import yaml

from mlpj.lift.act_model import build_lift_model, model_from_checkpoint
from mlpj.lift.config import checkpoint_decoder_layer, load_config, set_training_decoder
from mlpj.lift.eval.lift_protocol import record_training_settings


class DecoderConfigTests(unittest.TestCase):
    def test_old_config_and_rejected_values(self):
        settings = load_config()
        self.assertEqual(settings['model'].pop('decoder_output_layer'), 0)
        self.assertIsNone(settings['eval'].pop('decoder_output_layer'))
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'legacy.yaml'
            path.write_text(yaml.safe_dump(settings))
            self.assertEqual(load_config(path), load_config())
            for group in ('model', 'eval'):
                for value in [True, False, 0.0, '-1', 1, -2]:
                    with self.subTest(group=group, value=value):
                        settings[group]['decoder_output_layer'] = value
                        path.write_text(yaml.safe_dump(settings))
                        with self.assertRaisesRegex(ValueError, 'decoder_output_layer'):
                            load_config(path)
                del settings[group]['decoder_output_layer']

    def test_inference_records_checkpoint_layer_and_rejects_conflicts(self):
        self.assertEqual(checkpoint_decoder_layer({'model_args': {}}), 0)
        with self.assertRaisesRegex(ValueError, 'decoder_output_layer'):
            checkpoint_decoder_layer({}, -1)
        settings = load_config()
        ckpt = {'model_args': {'decoder_output_layer': -1}}
        record_training_settings(settings, ckpt)
        for group in ('model', 'eval'):
            self.assertEqual(settings[group]['decoder_output_layer'], -1)
        with self.assertRaisesRegex(ValueError, 'decoder_output_layer'):
            record_training_settings(settings, {'decoder_output_layer': 0})
        with self.assertRaisesRegex(ValueError, 'decoder_output_layer'):
            set_training_decoder(settings, 0)
        self.assertEqual(settings['model']['decoder_output_layer'], -1)
        for bad in (0, -1.0, True, None):
            with self.subTest(value=bad), self.assertRaisesRegex(ValueError, 'decoder_output_layer'):
                checkpoint_decoder_layer({**ckpt, 'parameters': {'model': {'decoder_output_layer': bad}}})


class TinyBackbone(torch.nn.Module):
    num_channels = 3

    def forward(self, image):
        return [image], [image.new_zeros(1, 16, *image.shape[-2:])]


class DecoderModelTests(unittest.TestCase):
    def test_training_and_reloaded_inference_use_the_same_layer(self):
        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), patch('detr.models.detr_vae.build_backbone',
                                                     side_effect=lambda args: TinyBackbone()):
            torch.manual_seed(42)
            state = torch.randn(2, 9)
            images = torch.randn(2, 2, 3, 2, 2)
            actions = torch.randn(2, 3, 7)
            mask = torch.zeros(2, 3, dtype=torch.bool)
            for index in (0, -1):
                with self.subTest(index=index):
                    args = Namespace(hidden_dim=16, dim_feedforward=32, pre_norm=False, nheads=4,
                                     enc_layers=1, dec_layers=4, num_queries=3, dropout=0.,
                                     camera_names=['agentview', 'robot0_eye_in_hand'], decoder_output_layer=index)
                    model = build_lift_model(args)
                    layers = []
                    model.transformer.register_forward_hook(lambda m, x, y: layers.append(y))
                    pred, pad, _ = model(state, images, None, actions, mask)
                    self.assertEqual(tuple(layers[0].shape), (4, 2, 3, 16))
                    torch.testing.assert_close(pred, model.action_head(layers[0][index]))
                    torch.testing.assert_close(pad, model.is_pad_head(layers[0][index]))
                    (pred - actions).abs().mean().backward()
                    active = [any(p.grad is not None and p.grad.abs().sum().item() > 0
                                  for p in block.parameters()) for block in model.transformer.decoder.layers]
                    self.assertEqual(active, [True] + [index == -1] * 3)

                    saved_args = vars(args).copy()
                    if index == 0:  # 历史 Lift 权重
                        del saved_args['decoder_output_layer']
                    checkpoint = {'model_args': saved_args, 'model': model.state_dict()}
                    loaded = model_from_checkpoint(checkpoint).eval()
                    with torch.no_grad():
                        expected = model.eval()(state, images, None)[0]
                        torch.testing.assert_close(loaded(state, images, None)[0], expected)
                    with self.assertRaisesRegex(ValueError, 'decoder_output_layer'):
                        model_from_checkpoint(checkpoint, -1 if index == 0 else 0)
                    with patch('detr.models.build_ACT_model', return_value=Namespace()), \
                            self.assertRaisesRegex(RuntimeError, 'decoder_output_layer'):
                        model_from_checkpoint(checkpoint)
