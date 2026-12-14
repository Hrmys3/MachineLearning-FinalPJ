"""训练入口CLI覆盖与YAML回退，不执行训练。"""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import yaml
from mlpj.lift.config import load_config
from mlpj.lift.eval.lift_protocol import parse_args
from mlpj.lift.train import train_act_lift, train_act_smoke
from mlpj.lift.train.train_act_lift import parse_training_config


class TrainingCliTests(unittest.TestCase):
    def test_yaml_fallback(self):
        with patch.object(sys, 'argv', ['train']):
            config = parse_training_config()
        self.assertEqual(config, load_config())

    def test_budget_and_output_override(self):
        original = load_config()
        with patch.object(sys, 'argv', ['train', '--budget', '50', '--output', 'outputs/lift/new_cli_test']):
            config = parse_training_config()
        self.assertEqual(config['train']['budget'], 50)
        self.assertEqual(config['train']['output'], 'outputs/lift/new_cli_test')
        original['train'].update(budget=50, output='outputs/lift/new_cli_test')
        original['eval']['checkpoint'] = 'outputs/lift/new_cli_test/checkpoint.pt'
        self.assertEqual(config, original)

    def test_training_snapshot_feeds_single_and_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'new'
            source = Path(directory) / 'old.yaml'
            original = load_config()
            original['eval']['checkpoint'] = 'historical/old.pt'
            source.write_text(yaml.safe_dump(original))
            argv = ['train', '--config', str(source), '--budget', '50', '--output', str(output),
                    '--decoder-output-layer', '-1']
            with patch.object(sys, 'argv', argv), patch.dict(os.environ, ACT_PRETRAINED='0'), \
                    patch.object(train_act_lift, 'run_training') as train:
                train_act_lift.main()
                with self.assertRaises(FileExistsError):
                    train_act_lift.main()
                train.assert_called_once()
            snapshot = output / 'parameters.yaml'
            self.assertEqual(load_config(source), original)
            for batch in [True, False]:
                argv = ['eval', '--config', str(snapshot), '--output', 'unused']
                with patch.object(sys, 'argv', argv):
                    args = parse_args(batch=batch)
                self.assertEqual(args.checkpoint, output / 'checkpoint.pt')
                self.assertEqual(args.settings['train']['budget'], 50)
                self.assertEqual(args.settings['model']['decoder_output_layer'], -1)
                self.assertIsNone(args.settings['eval']['decoder_output_layer'])
                with patch.object(sys, 'argv', argv + ['--decoder-output-layer', '0']):
                    self.assertEqual(parse_args(batch=batch).settings['eval']['decoder_output_layer'], 0)
                self.assertFalse(args.settings['train']['pretrained_backbone'])
                with patch.object(sys, 'argv', argv + ['--checkpoint', 'explicit.pt']):
                    self.assertEqual(parse_args(batch=batch).checkpoint, Path('explicit.pt'))

    def test_smoke_never_overwrites_existing_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(sys, 'argv', ['smoke', '--output', directory]), \
                    self.assertRaises(FileExistsError):
                train_act_smoke.main()

    def test_invalid_budget(self):
        with patch.object(sys, 'argv', ['train', '--budget', '30']):
            with self.assertRaises(SystemExit) as caught:
                parse_training_config()
        self.assertEqual(caught.exception.code, 2)
