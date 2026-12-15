"""只检查闭环调度、日志和资源保护，替身观测不计入任务结果。"""

from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import h5py
import numpy as np

from mlpj.common.performance import Timings
from mlpj.lift.config import load_config
from mlpj.lift.eval import eval_act_debug as debug
from mlpj.lift.eval import eval_act_one as runner


def observation(height=0.83):
    return {
        "robot0_eef_pos": np.array([0., 0., 0.9]),
        "robot0_eef_quat": np.array([0., 0., 0., 1.]),
        "robot0_gripper_qpos": np.array([0.02, -0.02]),
        "cube_pos": np.array([0., 0., height]),
        "agentview_image": np.zeros((2, 2, 3), dtype=np.uint8),
    }


class SingleRolloutTests(unittest.TestCase):
    def setUp(self):
        config = load_config()
        config["video"].update(save_rollout=False)
        config["eval"].update(execution_horizon=5, hold_trigger_height=0.06, hold_trigger_steps=2)
        self.args = Namespace(settings=config, initial_states="random", policy="act_hold", steps=7)
        self.runtime = Mock()
        chunk = np.zeros((20, 7))
        chunk[:, 0] = np.arange(20) / 20
        self.runtime.predict.return_value = (chunk, chunk, chunk)
        self.env = Mock(robots=[Mock(part_controllers={"right": object()})])
        self.env.model.mujoco_arena.table_offset = [0., 0., 0.8]
        self.flips = {"agentview": True, "robot0_eye_in_hand": True}
        self.timings = Timings(enabled=False)

    def simulate(self, heights, spec=None):
        self.env.step.side_effect = [(observation(z), 0., False, {}) for z in heights]
        self.env._check_success.side_effect = [z > 0.84 for z in heights]
        trace = runner.EpisodeTrace(self.args, self.flips, spec)
        diagnostics = Mock()
        hold, _ = runner.run_rollout(
            self.args, self.runtime, self.env, observation(), trace, self.timings, diagnostics,
        )
        return trace, trace.result(self.args, 11, hold), diagnostics

    def test_hold_starts_inside_chunk_and_stays_active(self):
        with patch.object(runner, "HoldController") as controller:
            controller.return_value.action.return_value = np.ones(7)
            controller.return_value.position = np.zeros(3)
            controller.return_value.quaternion = np.array([0., 0., 0., 1.])
            trace, result, diagnostics = self.simulate([0.85, 0.87, 0.87, 0.83, 0.87, 0.87, 0.87])
        self.assertEqual(result["first_success_step"], 1)
        self.assertEqual(result["hold_rule_start_step"], 4)
        self.assertEqual(result["first_native_failure_after_success"], 4)
        self.assertEqual(result["first_lift_hold_status"], "no_confirmed_lift")
        self.assertEqual([r["action_source"] for r in trace.rows], ["act"] * 3 + ["hold_rule"] * 4)
        self.assertEqual([r["chunk_offset"] for r in trace.rows], [0, 1, 2, 3, 4, 0, 1])
        self.assertEqual([r["action_0"] for r in trace.rows], [0., .05, .1, 1., 1., 1., 1.])
        self.runtime.predict.assert_called_once()
        diagnostics.prediction.assert_called_once()
        self.assertEqual(diagnostics.step.call_count, 7)

    def test_pure_act_partial_chunk_and_independent_geometry(self):
        self.args.policy = "act"
        self.args.settings["video"].update(save_rollout=True, frame_stride=3)
        with patch.object(runner, "clearance", side_effect=[.02] * 6 + [.021]):
            trace, result, diagnostics = self.simulate([0.87] * 6 + [0.83], {"geometric_clearance_m": .02})
        self.assertEqual(trace.frame_steps, [0, 3, 6, 7])
        self.assertEqual([r["chunk_id"] for r in trace.rows], [1] * 5 + [2, 2])
        self.assertTrue(all(r["action_source"] == "act" for r in trace.rows))
        self.assertIsNone(result["hold_rule_start_step"])
        self.assertFalse(result["success_final"])
        self.assertTrue(result["geometric_metrics"]["success_final"])
        self.assertEqual([r["geometric_success"] for r in trace.rows], [0] * 6 + [1])
        self.assertEqual(result["peak_cube_height_step"], 1)
        calls = diagnostics.prediction.call_args_list
        self.assertEqual([(c.args[0], c.args[1], c.args[5], c.args[6]) for c in calls],
                         [(0, 1, 5, 7), (5, 2, 5, 2)])

    def test_last_step_trigger_does_not_count_as_rule_action(self):
        with patch.object(runner, "HoldController") as controller:
            controller.return_value.position = np.zeros(3)
            controller.return_value.quaternion = np.array([0., 0., 0., 1.])
            trace, result, _ = self.simulate([0.83] * 5 + [0.87, 0.87])
        self.assertIsNone(result["hold_rule_start_step"])
        self.assertEqual(trace.rows[-1]["action_source"], "act")
        controller.return_value.action.assert_not_called()

    def test_temporal_ensemble_is_episode_local_and_never_overrides_hold(self):
        self.args.settings["eval"].update(temporal_ensemble=True, temporal_ensemble_m=0)
        trace, result, _ = self.simulate([0.83] * 7)
        self.assertTrue(result["temporal_ensemble"])
        self.assertEqual([r["te_contributors"] for r in trace.rows], [1] * 5 + [2, 2])
        self.assertEqual(trace.rows[5]["action_0"], .125)
        self.assertAlmostEqual(trace.rows[6]["action_0"], .175)
        with patch.object(runner, "HoldController") as controller:
            controller.return_value.action.return_value = np.ones(7)
            controller.return_value.position = np.zeros(3)
            controller.return_value.quaternion = np.array([0., 0., 0., 1.])
            trace, result, diagnostics = self.simulate([0.83] + [0.87] * 6)
        self.assertEqual([r["action_source"] for r in trace.rows], ["act_te"] * 3 + ["hold_rule"] * 4)
        self.assertEqual([r["te_contributors"] for r in trace.rows], [1] * 3 + [0] * 4)
        self.assertEqual(result["hold_rule_start_step"], 4)
        self.assertEqual(diagnostics.prediction.call_count, 1)

    def test_debug_uses_200_steps_and_first_five_actions_only(self):
        self.env.step.return_value = (observation(), 0., False, {})
        self.env._check_success.side_effect = lambda: self.env.step.call_count == 8
        frames, first = debug.debug_rollout(
            self.runtime, self.env, observation(), self.flips, self.args.settings["eval"], self.timings,
        )
        self.assertEqual((len(frames), first), (201, 8))
        self.assertEqual(self.runtime.predict.call_count, 40)
        self.assertEqual([c.args[0][0] for c in self.env.step.call_args_list], [0., .05, .1, .15, .2] * 40)

    def test_demo_camera_flips_are_independent(self):
        obs = observation()
        image = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
        obs["agentview_image"] = np.flipud(image)
        obs["robot0_eye_in_hand_image"] = image
        with TemporaryDirectory() as tmp, patch.object(runner, "BASE", Path(tmp)):
            folder = Path(tmp) / "episodes"
            folder.mkdir()
            with h5py.File(folder / "episode_0007.hdf5", "x") as f:
                f["state"] = [runner.state_vector(obs)]
                for camera in runner.CAMERAS:
                    f[f"images/{camera}"] = [image]
            flips = runner.demo_camera_flips(obs, 7)
        self.assertEqual(flips, {"agentview": True, "robot0_eye_in_hand": False})
        for camera in runner.CAMERAS:
            np.testing.assert_array_equal(runner.image_array(obs, camera, flips), image)

    def test_restore_error_closes_environment(self):
        suite = Mock()
        suite.make.return_value = self.env
        initial = runner.InitialState({"env_name": "Lift", "env_kwargs": {}}, np.zeros(3), "<mujoco/>")
        self.env.sim.get_state.return_value = np.ones(3)
        with self.assertRaisesRegex(ValueError, "仿真状态"):
            with runner.episode_environment(suite, initial, 100, self.timings):
                self.fail("恢复校验失败后不能开始闭环")
        self.env.close.assert_called_once()
        self.assertEqual(suite.make.call_args.kwargs["control_freq"], 20)
        self.assertEqual(suite.make.call_args.kwargs["camera_names"], ["agentview", "robot0_eye_in_hand"])

    def test_existing_episode_rejected_before_model_load(self):
        with TemporaryDirectory() as tmp, patch.object(runner, "evaluation_ids", return_value=[11]), \
                patch.object(runner, "PolicyRuntime") as runtime:
            self.args.output = Path(tmp)
            self.args.index = 0
            existing = Path(tmp) / "episode_0011"
            existing.mkdir()
            (existing / "result.json").write_text("prior")
            with self.assertRaises(FileExistsError):
                runner.main(self.args)
            runtime.assert_not_called()
            self.assertEqual((existing / "result.json").read_text(), "prior")

    def test_worker_reloads_after_error_and_keeps_nonzero_exit(self):
        args = Namespace(worker_indices="0,1,2")
        seen = []

        def episode(args, runtime):
            seen.append((args.index, runtime))
            if args.index == 1:
                raise RuntimeError("mock episode failure")
            return self.runtime

        with patch.object(runner, "parse_args", return_value=args), patch.object(runner, "main", episode), \
                patch.object(runner.traceback, "print_exc"), self.assertRaises(SystemExit) as exit_code:
            runner.run_worker()
        self.assertEqual(exit_code.exception.code, 1)
        self.assertEqual(seen, [(0, None), (1, self.runtime), (2, None)])
