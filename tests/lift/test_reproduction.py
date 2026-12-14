"""用临时的小型输入检查 Lift 数据保护与脚本间的参数传递。"""
from argparse import Namespace
from contextlib import chdir
import hashlib
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import h5py
import yaml

from mlpj.common import paths
from mlpj.lift.config import load_config
from mlpj.lift.data import prepare_random_lift_states
from mlpj.lift.eval.lift_protocol import record_training_settings
from mlpj.lift.eval.run_object_lift_validation import protocol_config
from mlpj.lift.tools import benchmark_speed


class ReproductionTests(unittest.TestCase):
    def test_stats_are_verified_and_never_overwritten(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with TemporaryDirectory() as root, chdir(root), patch.object(paths, 'PROJECT_ROOT', Path(root)), \
                patch.object(sys, 'argv', ['prepare']), patch('builtins.print'):
            data = Path('data/lift/robomimic_mt4_ph')
            (data / 'meta').mkdir(parents=True)
            (data / 'data').mkdir()
            (data / 'meta/robomimic_source_episodes.jsonl').write_text('\n'.join(
                json.dumps(dict(episode_index=i, source_task_key='lift')) for i in range(200)))
            pq.write_table(pa.table({
                'episode_index': list(range(200)), 'frame_index': [0] * 200, 'task_index': [0] * 200,
                'observation.state': [[0.] * 9] * 200, 'action': [[0.] * 7] * 200,
            }), data / 'data/demo.parquet')
            entry = 'mlpj.lift.data.prepare_lift_splits'
            runpy.run_module(entry, run_name='__main__')
            stats = Path('data/lift/lift_act/stats_train_50.json')
            # 用不同格式的等值文件区分真正复用与直接重写。
            compact = json.dumps(json.loads(stats.read_text()))
            stats.write_text(compact)
            runpy.run_module(entry, run_name='__main__')
            self.assertEqual(stats.read_text(), compact)
            changed = json.loads(compact)
            changed['state_mean'][0] = 1.
            stats.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, 'state_mean'):
                runpy.run_module(entry, run_name='__main__')
            self.assertEqual(json.loads(stats.read_text()), changed)

    def test_random_set_reuse_checks_both_files_hash_count_and_seed(self):
        with TemporaryDirectory() as root:
            path = Path(root) / 'random.hdf5'
            info = path.with_suffix('.json')
            cfg = Path(root) / 'parameters.yaml'
            settings = load_config()
            settings['random_set'].update(path=str(path), count=2, seed=13)
            cfg.write_text(yaml.safe_dump(settings))
            with h5py.File(path, 'x') as states:
                states.create_dataset('states', data=[[0.], [1.]])
                states.attrs['generation_seed'] = 13
            argv = ['prepare', '--config', str(cfg)]
            with patch.object(sys, 'argv', argv), self.assertRaises(FileExistsError):
                prepare_random_lift_states.main()
            with patch.object(sys, 'argv', argv + ['--reuse-existing']):
                with self.assertRaises(FileNotFoundError):
                    prepare_random_lift_states.main()
                manifest = dict(count=2, seed=13, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                for key, value in [('count', 1), ('seed', 14), ('sha256', 'wrong')]:
                    info.write_text(json.dumps({**manifest, key: value}))
                    with self.assertRaises(ValueError):
                        prepare_random_lift_states.main()
                info.write_text(json.dumps(manifest))
                prepare_random_lift_states.main()
                self.assertEqual(json.loads(info.read_text()), manifest)

    def test_evaluation_records_actual_checkpoint_training_budget(self):
        config = load_config()
        ids = list(range(50))
        checkpoint = dict(train_episode_ids=ids, stats={'episode_ids': ids}, training_seed=43)
        record_training_settings(config, checkpoint)
        self.assertEqual(config['train']['budget'], 50)
        self.assertEqual(config['train']['seed'], 43)
        checkpoint['stats']['episode_ids'] = ids[:20]
        with self.assertRaises(ValueError):
            record_training_settings(config, checkpoint)

    def test_object_protocol_requires_explicit_new_checkpoint(self):
        import torch

        with TemporaryDirectory() as root:
            path = Path(root) / 'new.pt'
            path.write_bytes(b'synthetic')
            config = load_config()
            config['eval'].update(checkpoint=str(path), execution_horizon=2)
            source = Path(root) / 'parameters.yaml'
            source.write_text(yaml.safe_dump(config))
            with self.assertRaisesRegex(ValueError, '历史复核'):
                protocol_config(Namespace(config=source, checkpoint=None, smoke=False))
            with patch.object(torch, 'load', return_value={'train_episode_ids': list(range(50))}):
                effective, _ = protocol_config(Namespace(config=None, checkpoint=path, smoke=True))
            self.assertEqual(effective['eval']['checkpoint'], str(path))
            self.assertEqual(effective['eval']['execution_horizon'], 2)
            self.assertEqual(effective['eval']['episode_ids'], [0])
            self.assertEqual(effective['train']['budget'], 50)

    def test_training_benchmark_freezes_variant_output(self):
        with TemporaryDirectory() as root:
            output = Path(root) / 'benchmark'
            argv = ['benchmark', '--kind', 'train', '--output', str(output),
                    '--variants', 'baseline', '--repeats', '1', '--prepare-only']
            with patch.object(sys, 'argv', argv):
                benchmark_speed.main()
            config = load_config(output / 'baseline_01.yaml')
            self.assertEqual(Path(config['eval']['checkpoint']), output / 'baseline_01/checkpoint.pt')
