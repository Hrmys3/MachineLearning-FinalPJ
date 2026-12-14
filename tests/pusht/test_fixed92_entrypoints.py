"""Portable path handling and collision checks without policy weights, GPU or Isaac."""

import hashlib
import json
import os
from pathlib import Path
from runpy import run_path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
ACT = ROOT / 'experiments/pusht/fixed_layout92_act_v1'
EXPERT = ACT.parent / 'fixed_layout92_expert_v1'
TRAIN = ROOT / 'scripts/pusht/train'


class Fixed92EntrypointTest(unittest.TestCase):
    def test_decoder_option_on_all_act_entrypoints(self):
        for name in ('train.py', 'analyze.py', 'build_correction_cache.py', 'server.py'):
            with self.subTest(entry=name):
                result = subprocess.run([sys.executable, '-B', ACT/name, '--help'], cwd=ROOT,
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('--decoder-output-layer {0,-1}', result.stdout)
        with TemporaryDirectory() as tmp:
            result = subprocess.run(
                ['bash', ACT/'run_development.sh', '0', 'unused', 'unused', Path(tmp)/'out',
                 '--decoder-output-layer', '1'], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn('expected decoder output layer', result.stderr)

    def test_service_checks_both_training_layers_and_offline_analysis(self):
        with patch.dict(sys.modules), patch.object(sys, 'path', [str(ACT), *sys.path]):
            resolve = run_path(str(ACT/'server.py'))['service_decoder_layer']
        first = {'decoder_output_layer': 0}
        last = {'decoder_output_layer': -1}
        with TemporaryDirectory() as tmp:
            args = SimpleNamespace(checkpoint_dir=Path(tmp)/'absolute', fuse_residual_dir=Path(tmp)/'residual',
                                   decoder_output_layer=None)
            for params in (first, last):
                self.assertEqual(resolve(args, params, {'metadata': params}, params),
                                 params['decoder_output_layer'])
            with self.assertRaisesRegex(ValueError, 'absolute and residual'):
                resolve(args, first, {'metadata': first}, last)
            with self.assertRaisesRegex(ValueError, 'offline analysis'):
                resolve(args, first, {'metadata': last}, None)
            with self.assertRaisesRegex(ValueError, '--decoder-output-layer'):
                resolve(args, last, {'metadata': last}, {})
            args.decoder_output_layer = 0
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                resolve(args, last, {'metadata': last}, None)
            with self.assertWarnsRegex(UserWarning, 'legacy weights'):
                self.assertEqual(resolve(args, {}, {}, {}), 0)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_external_checkout_does_not_redirect_official_data(self):
        with TemporaryDirectory() as tmp:
            external = Path(tmp) / 'official checkout'
            run = Path(tmp) / 'expert'
            paths = ACT / 'fixed92_paths.py'
            with patch.dict(os.environ, {}, clear=True):
                default = run_path(str(paths))
                os.environ['ROBODOJO_ROOT'] = str(external)
                os.environ['PUSHT_FIXED92_EXPERT_RUN'] = str(run)
                overridden = run_path(str(paths))
                os.environ['PUSHT_ROBODOJO_ROOT'] = str(external / 'other')
                explicit = run_path(str(paths))
            self.assertEqual(default['ROBODOJO'], (ROOT/'third_party/pusht/RoboDojo').resolve())
            self.assertEqual(overridden['XPOLICYLAB'], external/'XPolicyLab')
            self.assertEqual(overridden['EXPERT_RUN'], run)
            self.assertEqual(explicit['ROBODOJO'], external/'other')
            self.assertEqual(default['EPISODE_92'], overridden['EPISODE_92'])
            self.assertTrue(overridden['EPISODE_92'].is_relative_to(ROOT/'data/pusht'))
            self.assertEqual(default['digest'](paths), hashlib.sha256(paths.read_bytes()).hexdigest())

    def test_official_layout_zero_needs_no_fixed92_manifest_or_generated_client(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            official = run/'official'
            (run/'server').mkdir()
            (run/'server/protocol.json').write_text(json.dumps({'execution_horizon': 1, 'gpu_uuid': 'policy'}))
            (run/'server/port.json').write_text(json.dumps({'url': 'ws://127.0.0.1:1234'}))
            argv = [str(ACT/'client.py'), tmp, 'simulation', '--execution-horizon', '1',
                    '--development-layout', '0', '--official-root', str(official)]
            calls = []
            with (
                patch.dict(os.environ, {'PUSHT_FIXED92_EXPERT_RUN': str(run/'missing')}),
                patch.dict(sys.modules),
                patch.object(sys, 'path', [str(ACT), *sys.path]),
                patch.object(sys, 'argv', argv),
                patch('subprocess.check_output', return_value='3'),
                patch('runpy.run_path', return_value={'main': calls.append}) as entrypoint,
                self.assertRaises(SystemExit),
            ):
                run_path(argv[0])
            entrypoint.assert_called_once_with(str(ROOT/'scripts/pusht/checks/check_act_eval_link.py'))
            self.assertEqual(len(calls), 1)
            self.assertTrue(calls[0].verify_layout_file)
            self.assertEqual((calls[0].layout_id, calls[0].upstream_checkout), (0, official))

    def test_existing_experiment_is_never_reused(self):
        with TemporaryDirectory() as tmp:
            old = Path(tmp)/'server.log'
            old.write_text('previous result')
            commands = [
                [EXPERT/'reconstruct.py', '--device-id', '0', '--gpu-uuid', 'unused', '--output', tmp],
                [EXPERT/'package_demo.py', tmp, '--output', tmp],
                [ACT/'analyze.py', 'unused', '--report', old],
                [ACT/'train.py', '--output', tmp, '--gpu-uuid', 'unused'],
                [ACT/'build_correction_cache.py', '--output', tmp, '--gpu-uuid', 'unused'],
                [ACT/'server.py', '--checkpoint-dir', tmp, '--output', tmp, '--gpu-uuid', 'unused'],
                [TRAIN/'train_act_smoke.py', '--output', tmp, '--gpu-uuid', 'unused'],
                [TRAIN/'train_act.py', '--budget', 'train20', '--updates', '1', '--val-every', '1',
                 '--output', tmp, '--prepare-only'],
                [TRAIN/'overfit_act_batch.py', '--output', tmp, '--prepare-only'],
            ]
            for command in commands:
                with self.subTest(entry=command[0]):
                    result = subprocess.run([sys.executable, '-B', *command], cwd=ROOT, capture_output=True, text=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn('FileExistsError', result.stderr)
            result = subprocess.run(
                ['bash', ACT/'run_development.sh', '0', 'unused', 'unused', tmp],
                cwd=ROOT, capture_output=True, text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('already exists', result.stderr)
            self.assertEqual(list(Path(tmp).iterdir()), [old])
            self.assertEqual(old.read_text(), 'previous result')


if __name__ == '__main__':
    unittest.main()
