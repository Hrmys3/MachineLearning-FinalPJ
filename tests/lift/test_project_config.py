"""验证YAML配置与历史Python快照的等价读取，不运行仿真。"""
import copy
from pathlib import Path
import pprint
import sys
import tempfile
import unittest

from mlpj.common.paths import PROJECT_ROOT as ROOT
from mlpj.lift.config import load_config
import yaml


class ConfigTests(unittest.TestCase):
    def test_duplicate_keys_rejected_before_value_is_lost(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'duplicate.yaml'
            for text in ['eval: {}\neval: {}\n',
                         'eval:\n  precision: fp32\n  precision: amp_fp16\n']:
                path.write_text(text)
                with self.assertRaisesRegex(ValueError, '重复键'):
                    load_config(path)

    def test_checkpoint_follows_training_output_unless_pinned(self):
        path = ROOT / 'configs/lift/default.yaml'
        config = yaml.safe_load(path.read_text())
        self.assertIsNone(config['eval']['checkpoint'])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'custom.yaml'
            config['train']['output'] = 'outputs/lift/custom'
            path.write_text(yaml.safe_dump(config))
            self.assertEqual(load_config(path)['eval']['checkpoint'], 'outputs/lift/custom/checkpoint.pt')
            config['eval']['checkpoint'] = 'archived/checkpoint.pt'
            path.write_text(yaml.safe_dump(config))
            self.assertEqual(load_config(path)['eval']['checkpoint'], 'archived/checkpoint.pt')

    def test_legacy_snapshot_equivalence(self):
        expected = load_config(ROOT / 'configs/lift/default.yaml')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'parameters.py'
            path.write_text('CONFIG = ' + pprint.pformat(expected))
            self.assertEqual(load_config(path), expected)
            path = Path(directory) / 'parameters.yaml'
            path.write_text(yaml.safe_dump(expected))
            self.assertEqual(load_config(path), expected)

    def test_invalid_protocol_is_rejected(self):
        config = copy.deepcopy(load_config(ROOT / 'configs/lift/default.yaml'))
        config['eval']['control_freq'] = 10
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'invalid.yaml'
            path.write_text(yaml.safe_dump(config))
            with self.assertRaises(ValueError):
                load_config(path)


if __name__ == '__main__':
    unittest.main()
