"""时间集成（temporal ensembling）边界检查，无需 CUDA 或仿真。"""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import yaml

from mlpj.lift.config import load_config
from mlpj.lift.eval import lift_protocol
from mlpj.lift.eval.temporal_ensemble import TemporalEnsembler


class TemporalEnsemblerTests(unittest.TestCase):
    def test_single_block_equals_raw_action(self):
        ens = TemporalEnsembler(window=5, decay=0.01)
        chunk = np.arange(20, dtype=float).reshape(10, 2) * 0.05
        ens.add(0, chunk)
        np.testing.assert_allclose(ens.action(3), np.clip(chunk[3], -1, 1))

    def test_zero_decay_averages_overlapping_blocks(self):
        ens = TemporalEnsembler(window=5, decay=0.0)
        first = np.full((10, 7), 0.2)
        second = np.full((10, 7), 0.6)
        ens.add(0, first)
        ens.add(5, second)
        # 绝对步号 5..9 同时被两个块覆盖，等权平均应为 0.4
        np.testing.assert_allclose(ens.action(7), np.full(7, 0.4), atol=1e-12)

    def test_latest_block_dominates_with_large_decay(self):
        ens = TemporalEnsembler(window=5, decay=1000.0)
        ens.add(0, np.full((10, 7), 0.2))
        ens.add(5, np.full((10, 7), 0.6))
        np.testing.assert_allclose(ens.action(7), np.full(7, 0.6), atol=1e-9)

    def test_window_drops_oldest_block(self):
        ens = TemporalEnsembler(window=1, decay=0.0)
        ens.add(0, np.full((10, 7), 0.2))
        ens.add(5, np.full((10, 7), 0.6))
        # 只有最新块保留，步号 5..9 覆盖，7 应等于 0.6
        np.testing.assert_allclose(ens.action(7), np.full(7, 0.6), atol=1e-12)
        # 步号 0..4 已无块覆盖
        self.assertIsNone(ens.action(0))

    def test_no_block_returns_none(self):
        ens = TemporalEnsembler()
        self.assertIsNone(ens.action(0))
        self.assertEqual(ens.last_contributors, 0)

    def test_action_clipped_to_range(self):
        ens = TemporalEnsembler(window=2, decay=0.0)
        ens.add(0, np.full((5, 7), 3.0))
        np.testing.assert_allclose(ens.action(2), np.full(7, 1.0))

    def test_reset_clears_history(self):
        ens = TemporalEnsembler(window=3)
        ens.add(0, np.ones((5, 7)))
        ens.reset()
        self.assertIsNone(ens.action(0))

    def test_gripper_latest_keeps_newest_command(self):
        ens = TemporalEnsembler(window=5, decay=0.0, average_gripper=False)
        old = np.zeros((10, 7))
        old[:, -1] = -1.0
        new = np.zeros((10, 7))
        new[:, -1] = 1.0
        ens.add(0, old)
        ens.add(5, new)
        action = ens.action(7)
        # 位姿维等权平均仍为 0，夹爪维取最新块的 +1
        np.testing.assert_allclose(action[:-1], np.zeros(6), atol=1e-12)
        self.assertAlmostEqual(action[-1], 1.0)

    def test_gripper_average_dilutes_command(self):
        ens = TemporalEnsembler(window=5, decay=0.0, average_gripper=True)
        old = np.zeros((10, 7))
        old[:, -1] = -1.0
        new = np.zeros((10, 7))
        new[:, -1] = 1.0
        ens.add(0, old)
        ens.add(5, new)
        self.assertAlmostEqual(ens.action(7)[-1], 0.0)

    def test_invalid_parameters_rejected(self):
        with self.assertRaises(ValueError):
            TemporalEnsembler(window=0)
        with self.assertRaises(ValueError):
            TemporalEnsembler(decay=-1.0)
        with self.assertRaises(ValueError):
            TemporalEnsembler().add(0, np.zeros(7))
        for bad in (True, 0.1):
            with self.assertRaises(ValueError):
                TemporalEnsembler(window=bad)
        for bad in (True, np.nan, np.inf):
            with self.assertRaises(ValueError):
                TemporalEnsembler(decay=bad)
        with self.assertRaises(ValueError):
            TemporalEnsembler().add(0, np.full((2, 7), np.nan))

    def test_absolute_alignment_and_maximum_overlap(self):
        ens = TemporalEnsembler(window=10, decay=0.01)
        for start in range(0, 25, 5):
            ens.add(start, (np.arange(20) / 20)[:, None])
        weights = np.exp(-0.01 * np.arange(4))
        expected = np.average([0., .25, .50, .75], weights=weights)
        np.testing.assert_allclose(ens.action(20), [expected])
        self.assertEqual(ens.last_contributors, 4)
        self.assertIsNone(ens.action(40))
        self.assertEqual(ens.last_contributors, 0)


class ProtocolTests(unittest.TestCase):
    def parse(self, *options):
        with patch.object(sys, "argv", ["test", "--output", "unused", *options]):
            return lift_protocol.parse_args(batch=True)

    def test_cli_settings_survive_worker_round_trip_and_can_be_disabled(self):
        self.assertIsNone(TemporalEnsembler.from_settings(self.parse().settings["eval"]))
        args = self.parse("--temporal-ensemble", "--te-window", "3", "--te-m", "0",
                          "--te-gripper", "latest", "--initial-states", "heldout")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "parameters.yaml"
            path.write_text(yaml.safe_dump(args.settings))
            settings = load_config(path)["eval"]
            self.assertEqual(settings["initial_states"], "heldout")
            ens = TemporalEnsembler.from_settings(settings)
            self.assertEqual((ens.window, ens.decay, ens.average_gripper), (3, 0., False))
            self.assertFalse(self.parse("--config", str(path), "--no-temporal-ensemble").temporal_ensemble)

    def test_invalid_cli_overrides_rejected(self):
        for option in (("--te-m", "nan"), ("--te-m", "-1"), ("--te-window", "0")):
            with self.assertRaises(SystemExit):
                self.parse(*option)

    def test_heldout_is_disjoint_and_requires_training_metadata(self):
        splits = json.loads(lift_protocol.SPLITS.read_text())
        args = self.parse("--initial-states", "heldout")
        self.assertEqual(lift_protocol.evaluation_ids(args), splits["heldout"])
        args.settings["eval"]["episode_ids"] = [splits["valid"][0]]
        with self.assertRaises(ValueError):
            lift_protocol.evaluation_ids(args)
        ids = splits["train_50"]
        checkpoint = {"train_episode_ids": ids, "stats": {"episode_ids": ids}}
        lift_protocol.record_training_settings(args.settings, checkpoint)
        bad_ids = ids[:-1] + splits["heldout"][:1]
        for invalid in ({}, checkpoint | {"stats": {}}, checkpoint | {"train_episode_ids": bad_ids},
                        checkpoint | {"stats": {"episode_ids": bad_ids}}):
            with self.assertRaises(ValueError):
                lift_protocol.record_training_settings(args.settings, invalid)


if __name__ == "__main__":
    unittest.main()
