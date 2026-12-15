"""单初态 Lift 闭环评测。每个 worker 复用策略，每轮独立创建仿真环境。"""

from contextlib import ExitStack, chdir, contextmanager
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import time
import traceback

import h5py
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from mlpj.common import paths
from mlpj.common.performance import Timings, precision_context, runtime_info
from mlpj.lift.act_model import model_from_checkpoint
from mlpj.lift.eval.lift_protocol import (
    FirstLiftMetric,
    HoldController,
    evaluation_ids,
    experiment_config,
    parse_args,
    record_training_settings,
)
from mlpj.lift.eval.rollout_video import save_rollout_gif
from mlpj.lift.eval.temporal_ensemble import TemporalEnsembler
from mlpj.lift.object_variants import clearance, verify_variant

BASE = paths.PROJECT_ROOT / "data/lift/lift_act"
SOURCE = paths.PROJECT_ROOT / "data/lift/robomimic_source/v1.5/lift/ph/demo_v15.hdf5"
MAPPING = paths.PROJECT_ROOT / "data/lift/robomimic_mt4_ph/meta/robomimic_source_episodes.jsonl"
CAMERAS = ["agentview", "robot0_eye_in_hand"]
CONTROL_FREQ = 20
STABLE_STEPS = 10


@dataclass
class InitialState:
    metadata: dict
    state: np.ndarray
    xml: str
    object_spec: dict | None = None


def decode(value: str | bytes) -> str:
    return value.decode() if isinstance(value, bytes) else value


def load_demo(episode_id: int) -> InitialState:
    """将社区数据编号映射至官方示范，恢复其模型和首帧状态。"""
    entries = (json.loads(line) for line in MAPPING.read_text().splitlines() if line.strip())
    entry = next(row for row in entries if row["episode_index"] == episode_id)
    with h5py.File(SOURCE, "r") as f:
        demo = f["data"][entry["source_demo_key"]]
        return InitialState(
            json.loads(decode(f["data"].attrs["env_args"])),
            demo["states"][0],
            decode(demo.attrs["model_file"]),
        )


def load_random_state(path: Path, episode_id: int) -> InitialState:
    """随机初态编号是已校验开发集中的行号，不用于查找专家示范。"""
    with h5py.File(paths.PROJECT_ROOT / path, "r") as f:
        variant = f.attrs.get("object_variant")
        return InitialState(
            json.loads(decode(f.attrs["env_args"])),
            f["states"][episode_id],
            decode(f.attrs["model_xml"]),
            json.loads(decode(variant)) if variant is not None else None,
        )


@contextmanager
def episode_environment(suite, initial: InitialState, steps: int, timings: Timings):
    """每轮单独恢复 XML、控制器和观测缓存，异常退出时也释放相机资源。"""
    kwargs = initial.metadata["env_kwargs"].copy()
    kwargs.update(
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=CAMERAS,
        camera_heights=256,
        camera_widths=256,
        lite_physics=False,
        horizon=max(250, steps + 1),
        control_freq=CONTROL_FREQ,
    )
    env = suite.make(initial.metadata["env_name"], **kwargs)
    try:
        env.reset()
        env.reset_from_xml_string(env.edit_model_xml(initial.xml))
        env.sim.reset()
        env.sim.set_state_from_flattened(initial.state)
        env.sim.forward()
        env.robots[0].reset(deterministic=True)
        env.sim.set_state_from_flattened(initial.state)
        env.sim.forward()
        env._update_observables(force=True)
        obs = env._get_observations()
        if not np.allclose(env.sim.get_state().flatten(), initial.state, atol=1e-10, rtol=0):
            raise ValueError("恢复后的仿真状态不匹配")
        yield env, obs
    finally:
        with timings.stage("environment_close"):
            env.close()


def state_vector(obs: dict) -> np.ndarray:
    """PH 状态依次为末端位置、xyzw 四元数和两个夹爪滑动关节位置。"""
    return np.concatenate([obs["robot0_eef_pos"], obs["robot0_eef_quat"], obs["robot0_gripper_qpos"]])


def demo_camera_flips(obs: dict, episode_id: int) -> dict[str, bool]:
    """逐路比较示范缓存首帧，只对有对应示范的验证初态使用。"""
    flips = {}
    with h5py.File(BASE / "episodes" / f"episode_{episode_id:04d}.hdf5", "r") as f:
        for camera in CAMERAS:
            recorded = f[f"images/{camera}"][0].astype(np.float32)
            raw = obs[f"{camera}_image"]
            errors = [np.mean((image.astype(np.float32) - recorded) ** 2) for image in (raw, np.flipud(raw))]
            flips[camera] = bool(errors[1] < errors[0])
            print(camera, "raw/flipped MSE:", errors, "flip:", flips[camera], flush=True)
        expected = f["state"][0]
    print("Initial state max difference:", np.max(np.abs(state_vector(obs) - expected)))
    return flips


def image_array(obs: dict, camera: str, flips: dict) -> np.ndarray:
    image = obs[f"{camera}_image"]
    return np.flipud(image).copy() if flips[camera] else image.copy()


class PolicyRuntime:
    """跨轮复用权重和归一化参数。动作块、翻转方向及规则状态只属于当前轮。"""

    def __init__(self, args):
        started = time.perf_counter()
        settings = args.settings["eval"]
        threads = args.settings["performance"].get("torch_threads")
        if threads is not None:
            torch.set_num_threads(threads)
        self.ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        if self.ckpt["camera_names"] != CAMERAS:
            raise ValueError("checkpoint 相机顺序不匹配")
        # 训练权重包含视觉骨干，推理不再下载 ImageNet 权重。
        os.environ["ACT_PRETRAINED"] = "0"
        model = model_from_checkpoint(self.ckpt, settings.get("decoder_output_layer")).cuda()
        model.eval()
        self.model = torch.compile(model) if settings["compile_model"] else model
        self.mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        torch.cuda.synchronize()
        self.load_seconds = time.perf_counter() - started

    def inputs(self, obs: dict, flips: dict) -> tuple[torch.Tensor, torch.Tensor]:
        stats = self.ckpt["stats"]
        state = (state_vector(obs) - np.asarray(stats["state_mean"])) / np.asarray(stats["state_std"])
        images = np.stack([image_array(obs, camera, flips) for camera in CAMERAS])
        images = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255
        images = F.interpolate(images, tuple(self.ckpt["image_size"]), mode="bilinear", align_corners=False)
        images = ((images - self.mean) / self.std).unsqueeze(0).cuda()
        state = torch.tensor(state, dtype=torch.float32, device="cuda").unsqueeze(0)
        return state, images

    def predict(self, obs: dict, flips: dict, settings: dict, timings: Timings):
        """保留标准化、反标准化、裁剪后的三份动作，供阶段诊断对照。"""
        state, images = self.inputs(obs, flips)
        grad_context = torch.inference_mode if settings["inference_mode"] else torch.no_grad
        with timings.stage("model_forward", gpu=True), grad_context(), precision_context(settings["precision"]):
            prediction, _, _ = self.model(state, images, None)
        with timings.stage("action_to_cpu"):
            normalized = prediction[0].float().cpu().numpy()
        stats = self.ckpt["stats"]
        raw = normalized * np.asarray(stats["action_std"]) + np.asarray(stats["action_mean"])
        if not np.isfinite(raw).all():
            raise ValueError("ACT 预测动作包含非有限值")
        return normalized, raw, np.clip(raw, -1, 1)


def record_checkpoint(args, config: dict, ckpt: dict) -> None:
    settings = args.settings["eval"]
    record_training_settings(args.settings, ckpt)
    config.update(
        decoder_output_layer=settings["decoder_output_layer"],
        prediction_horizon=ckpt["model_args"]["num_queries"],
        inference_image_size=ckpt["image_size"],
        training_seed=ckpt.get("training_seed", config["training_seed"]),
    )
    if settings["execution_horizon"] > config["prediction_horizon"]:
        raise ValueError("执行长度不能超过 checkpoint 预测长度")


class SuccessHistory:
    """分别跟踪首次越线、固定连续 10 步与配置的首次抬升保持窗口。"""

    def __init__(self, settings: dict):
        self.metric = FirstLiftMetric(settings["metric_confirmation_steps"], settings["metric_hold_seconds"])
        self.first_success = None
        self.first_stable = None
        self.first_loss = None
        self.max_streak = 0
        self.final = False

    def update(self, success: bool) -> None:
        self.metric.update(success)
        self.final = success
        self.max_streak = max(self.max_streak, self.metric.streak)
        if success and self.first_success is None:
            self.first_success = self.metric.step
        if self.metric.streak >= STABLE_STEPS and self.first_stable is None:
            self.first_stable = self.metric.step
        if not success and self.first_success is not None and self.first_loss is None:
            self.first_loss = self.metric.step

    def summary(self) -> dict:
        return {
            **self.metric.result(),
            "success_any": self.first_success is not None,
            "success_final": bool(self.final),
            "stable_native_success_10_steps": self.max_streak >= STABLE_STEPS,
        }


class HoldRule:
    """独立判断接管高度。满足触发条件后，从下一步起替代 ACT，包括当前块的余下动作。"""

    def __init__(self, policy: str, settings: dict):
        self.controller = None
        if policy == "act_hold":
            self.controller = HoldController(settings["hold_position_gain"], settings["hold_rotation_gain"])
        self.height = settings["hold_trigger_height"]
        self.required = settings["hold_trigger_steps"]
        self.streak = 0
        self.start = None

    def update(self, env, obs: dict, step: int) -> None:
        if self.controller is None or self.start is not None:
            return
        threshold = env.model.mujoco_arena.table_offset[2] + self.height
        self.streak = self.streak + 1 if obs["cube_pos"][2] > threshold else 0
        if self.streak >= self.required:
            self.controller.activate(obs, env.robots[0].part_controllers["right"])
            self.start = step + 1

    def summary(self, steps: int) -> dict:
        activated = self.start is not None
        return {
            "hold_rule_start_step": self.start if activated and self.start <= steps else None,
            "hold_target_position": self.controller.position.tolist() if activated else None,
            "hold_target_quaternion_xyzw": self.controller.quaternion.tolist() if activated else None,
        }


def step_row(step, chunk_id, offset, source, action, reward, before, obs, success, streak) -> dict:
    """记录实际执行的动作及其前后观测。两个滑动关节坐标之差仅作为开度代理量。"""
    before_eef, before_cube, before_gripper = before
    gripper = obs["robot0_gripper_qpos"]
    eef = obs["robot0_eef_pos"]
    cube = obs["cube_pos"]
    row = {
        "step": step,
        "action_source": source,
        "time_s": step / CONTROL_FREQ,
        "chunk_id": chunk_id,
        "chunk_offset": offset,
        "reward": float(reward),
        "native_success": int(success),
        "success_streak_steps": streak,
        "gripper_command": float(action[-1]),
        "gripper_q0_before": float(before_gripper[0]),
        "gripper_q1_before": float(before_gripper[1]),
        "gripper_q0_after": float(gripper[0]),
        "gripper_q1_after": float(gripper[1]),
        "gripper_aperture_proxy": float(abs(gripper[0] - gripper[1])),
        "cube_z_before": float(before_cube[2]),
        "cube_z_after": float(cube[2]),
        "cube_dz": float(cube[2] - before_cube[2]),
        "eef_z_before": float(before_eef[2]),
        "eef_z_after": float(eef[2]),
        "eef_cube_distance": float(np.linalg.norm(eef - cube)),
    }
    for i, value in enumerate(action):
        row[f"action_{i}"] = float(value)
    for label, position in (("eef", eef), ("cube", cube)):
        for axis, value in zip("xyz", position):
            row[f"{label}_{axis}"] = float(value)
    return row


class EpisodeTrace:
    """单轮轨迹及视频。原生高度与跨物体最低点高度各自计分。"""

    def __init__(self, args, flips: dict, object_spec: dict | None):
        settings = args.settings["eval"]
        self.native = SuccessHistory(settings)
        self.geometric = SuccessHistory(settings) if object_spec else None
        self.object_spec = object_spec
        self.flips = flips
        self.video = args.settings["video"]
        self.steps = args.steps
        self.frames = []
        self.frame_steps = []
        self.rows = []

    def capture(self, step: int, obs: dict) -> None:
        if self.video["save_rollout"] and (step % self.video["frame_stride"] == 0 or step == self.steps):
            self.frames.append(Image.fromarray(image_array(obs, "agentview", self.flips)))
            self.frame_steps.append(step)

    def record(self, env, obs, before, action, reward, source, step, chunk_id, offset, contributors=None) -> None:
        success = bool(env._check_success())
        self.native.update(success)
        streak = self.native.metric.streak
        row = step_row(step, chunk_id, offset, source, action, reward, before, obs, success, streak)
        if contributors is not None:
            row["te_contributors"] = contributors
        if self.geometric is not None:
            bottom = clearance(env, self.object_spec)
            self.geometric.update(bottom > self.object_spec["geometric_clearance_m"])
            row["object_bottom_clearance"] = bottom
            row["geometric_success"] = int(self.geometric.final)
        self.rows.append(row)
        self.capture(step, obs)
        if step % 5 == 0:
            print(
                f"step={step:03d} grip_cmd={action[-1]:+.3f} "
                f"aperture={row['gripper_aperture_proxy']:.4f} cube_z={row['cube_z_after']:.4f} "
                f"success={success} streak={streak}", flush=True,
            )

    def result(self, args, episode_id: int, hold: HoldRule) -> dict:
        peak = max(self.rows, key=lambda row: row["cube_z_after"])
        # 峰值后的负指令仅供排错，不参与接管或成功判定。
        negative_after_peak = next(
            (r["step"] for r in self.rows[peak["step"]:] if r["gripper_command"] < -0.2), None,
        )
        native = self.native
        result = {
            **native.metric.result(),
            "policy": args.policy,
            **hold.summary(self.steps),
            "episode_id": episode_id,
            "initial_states": args.initial_states,
            **({"validation_episode": episode_id} if args.initial_states == "valid" else {}),
            "steps": self.steps,
            "success_any": native.first_success is not None,
            "success_final": native.final,
            "first_success_step": native.first_success,
            "image_flips": self.flips,
            "execution_horizon": args.settings["eval"]["execution_horizon"],
            "max_native_success_streak_steps": native.max_streak,
            "max_native_success_streak_seconds": native.max_streak / CONTROL_FREQ,
            "stable_native_success_10_steps": native.max_streak >= STABLE_STEPS,
            "first_stable_success_confirmation_step": native.first_stable,
            "first_native_failure_after_success": native.first_loss,
            "peak_cube_height": peak["cube_z_after"],
            "peak_cube_height_step": peak["step"],
            "first_negative_gripper_command_after_peak": negative_after_peak,
        }
        settings = args.settings["eval"]
        if settings.get("temporal_ensemble"):
            result.update({key: value for key, value in settings.items() if key.startswith("temporal_ensemble")})
        if self.geometric is not None:
            result["object_variant"] = self.object_spec
            result["geometric_metrics"] = self.geometric.summary()
        return result

    def save(self, output: Path, result: dict, timings: Timings) -> None:
        with (output / "steps.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        if self.frames:
            with timings.stage("gif_encoding"):
                save_rollout_gif(self.frames, self.frame_steps, output / "rollout.gif")
        payload = json.dumps(result, indent=2)
        (output / "result.json").write_text(payload)
        print(payload)
        if self.frames:
            print("GIF:", (output / "rollout.gif").resolve())


def run_rollout(args, runtime, env, obs, trace, timings, diagnostics=None):
    """每次预测 K 步，最多执行前 H 步。记录的步数从 1 开始，块内偏移从 0 开始。"""
    settings = args.settings["eval"]
    horizon = settings["execution_horizon"]
    # 模型可以跨回合复用，预测历史只属于本回合。
    ensemble = TemporalEnsembler.from_settings(settings)
    hold = HoldRule(args.policy, settings)
    trace.capture(0, obs)
    started = time.perf_counter()
    for chunk_id, start in enumerate(range(0, args.steps, horizon), start=1):
        remaining = args.steps - start
        with timings.stage("policy_predict_total"):
            if hold.start is None:
                normalized, raw, chunk = runtime.predict(obs, trace.flips, settings, timings)
                if ensemble is not None:
                    ensemble.add(start, chunk)
                if diagnostics is not None:
                    diagnostics.prediction(start, chunk_id, normalized, raw, chunk, horizon, remaining, obs)

        for offset in range(min(horizon, remaining)):
            step = start + offset + 1
            if hold.start is not None:
                action, source = hold.controller.action(obs), "hold_rule"
            elif ensemble is not None:
                action, source = ensemble.action(step - 1), "act_te"
                if action is None:
                    raise ValueError(f"时间集成未覆盖第 {step} 步")
            else:
                action, source = chunk[offset], "act"

            before = (obs["robot0_eef_pos"].copy(), obs["cube_pos"].copy(), obs["robot0_gripper_qpos"].copy())
            if diagnostics is not None:
                snapshot = diagnostics.snapshot(obs)
            with timings.stage("env_step_including_render"):
                obs, reward, _, _ = env.step(action)
            if diagnostics is not None:
                diagnostics.step(step, source, action, snapshot, diagnostics.snapshot(obs))
            contributors = None
            if ensemble is not None:
                contributors = ensemble.last_contributors if source == "act_te" else 0
            trace.record(env, obs, before, action, reward, source, step, chunk_id, offset, contributors)
            hold.update(env, obs, step)

        if step % CONTROL_FREQ == 0:
            print("step:", step, "success:", trace.native.final, "cube_z:", float(obs["cube_pos"][2]), flush=True)
    return hold, time.perf_counter() - started


def run_episode(args, runtime, episode_id, config, output, timings) -> float:
    # 保留原计时范围，框架首次导入不计入环境初始化。
    import robosuite as suite

    settings = args.settings["eval"]
    with ExitStack() as resources:
        with timings.stage("environment_setup"):
            if args.initial_states == "random":
                initial = load_random_state(Path(args.settings["random_set"]["path"]), episode_id)
            else:
                initial = load_demo(episode_id)
            env, obs = resources.enter_context(episode_environment(suite, initial, args.steps, timings))
            if args.initial_states == "valid":
                flips = demo_camera_flips(obs, episode_id)
            else:
                # 保留集与随机集均无训练缓存，按同一实时渲染约定翻转两路图像。
                flips = {camera: True for camera in CAMERAS}
        if initial.object_spec:
            config.update(
                object_variant=initial.object_spec,
                verified_compiled_object=verify_variant(env, initial.object_spec),
                geometric_protocol="lowest point clearance above table >0.02m; original center-height rule/metrics retained",
            )
            (output / "config.json").write_text(json.dumps(config, indent=2))

        trace = EpisodeTrace(args, flips, initial.object_spec)
        diagnostics = None
        if settings["phase_diagnostics"]:
            from mlpj.lift.eval.phase_diagnostics import PhaseDiagnostics
            diagnostics = PhaseDiagnostics(output, env)
            resources.callback(diagnostics.close)
        hold, elapsed = run_rollout(args, runtime, env, obs, trace, timings, diagnostics)
        trace.save(output, trace.result(args, episode_id, hold), timings)
    return elapsed


def main(args=None, runtime=None):
    """运行一个初态，返回可供同一 worker 下一轮复用的策略。"""
    started = time.perf_counter()
    args = args or parse_args()
    ids = evaluation_ids(args)
    if not 0 <= args.index < len(ids):
        raise ValueError(f"初态索引 {args.index} 超出范围，当前共有 {len(ids)} 个初态")
    episode_id = ids[args.index]
    output = args.output / f"episode_{episode_id:04d}"
    # 模型加载前就拒绝复用目录，若中途失败也保留已有的运行配置。
    output.mkdir(parents=True, exist_ok=False)
    config = experiment_config(args)
    (output / "config.json").write_text(json.dumps(config, indent=2))
    perf = args.settings["performance"]
    timings = Timings(perf["timing_enabled"], perf["cuda_events"])
    loaded_here = runtime is None
    if loaded_here:
        runtime = PolicyRuntime(args)
    record_checkpoint(args, config, runtime.ckpt)
    (output / "config.json").write_text(json.dumps(config, indent=2))

    elapsed = run_episode(args, runtime, episode_id, config, output, timings)
    report = {
        **timings.report(), **runtime_info(),
        "kind": "episode",
        "parameters": args.settings,
        "episode_id": episode_id,
        "memory_peak_scope": "worker lifetime",
        "model_loaded_here": loaded_here,
        "model_load_seconds": runtime.load_seconds if loaded_here else 0.0,
        "rollout_seconds": elapsed,
        "steps": args.steps,
        "sim_steps_per_second": args.steps / elapsed,
        "episode_wall_seconds": time.perf_counter() - started,
    }
    (output / "performance.json").write_text(json.dumps(report, indent=2))
    return runtime


def run_worker() -> None:
    args = parse_args()
    indices = [int(i) for i in args.worker_indices.split(",")] if args.worker_indices else [args.index]
    runtime = None
    failed = False
    # 批量父进程收集日志。单轮失败后重建策略并继续，最后仍以非零状态退出。
    for index in indices:
        args.index = index
        try:
            runtime = main(args, runtime)
        except Exception:
            failed = True
            traceback.print_exc()
            runtime = None
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    # CLI 的配置读取与源码快照使用仓库相对路径，导入模块不改变工作目录。
    with chdir(paths.PROJECT_ROOT):
        run_worker()
