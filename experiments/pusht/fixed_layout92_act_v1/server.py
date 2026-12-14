"""仅监听本机回环地址的真实ACT有界回合诊断服务。"""
import argparse
import asyncio
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time

from fixed92_paths import ROOT, XPOLICYLAB as UPSTREAM, digest

sys.path.insert(0, str(ROOT / 'src'))
from mlpj.pusht.decoder import add_decoder_argument, configure_decoder, decoder_source, training_layer


def service_decoder_layer(args, frozen, offline, residual_params):
    """核对训练、单模型离线分析及可选的第二份训练记录。"""
    layer = training_layer(args.checkpoint_dir, frozen, args.decoder_output_layer)
    metadata = offline.get('metadata') or {}
    if 'decoder_output_layer' in frozen or 'decoder_output_layer' in metadata:
        recorded = metadata.get('decoder_output_layer')
        if type(recorded) is not int or recorded != layer:
            raise ValueError('Decoder output layer differs from offline analysis')
    if residual_params is not None:
        residual_layer = training_layer(args.fuse_residual_dir, residual_params, args.decoder_output_layer)
        if residual_layer != layer:
            raise ValueError('absolute and residual Decoder output layers differ')
    return layer


def bind_checkpoint(checkpoint_dir, output, choice, training_result):
    """Bind the selected immutable training artifact to upstream ACT's fixed filename."""
    checkpoint_name = f'policy_{choice}.ckpt'
    checkpoint = checkpoint_dir / checkpoint_name
    stats = checkpoint_dir / 'dataset_stats.pkl'
    if not training_result['ok'] or not checkpoint.is_file() or not stats.is_file():
        raise ValueError(f'invalid training result or missing model artifacts: {checkpoint}')
    checkpoint_hash = digest(checkpoint)
    last = checkpoint_dir / 'policy_last.ckpt'
    if not last.is_file() or digest(last) != training_result['checkpoint_sha256']:
        raise ValueError('last checkpoint differs from training result')
    if choice == 'best' and training_result.get('best_update') is None:
        raise ValueError('best checkpoint has no recorded best update')
    model_dir = output / 'model_binding'
    model_dir.mkdir()
    (model_dir / 'policy_last.ckpt').symlink_to(checkpoint)
    (model_dir / 'dataset_stats.pkl').symlink_to(stats)
    if digest(model_dir / 'policy_last.ckpt') != checkpoint_hash or digest(model_dir / 'dataset_stats.pkl') != digest(stats):
        raise ValueError('model binding does not resolve to selected artifacts')
    return model_dir, checkpoint_name, checkpoint_hash


def main(args):
    if args.max_existing_gpu_mib < 0 or not 0 <= args.max_existing_gpu_utilization <= 100:
        raise ValueError('invalid authorized GPU usage limits')
    if not 1 <= args.max_actions <= (1500 if args.evaluation else 51):
        raise ValueError('invalid max-actions')
    if args.overlap_targets and not args.fuse_residual_dir:
        raise ValueError('overlap requires the per-step fusion policy')
    if not 0 <= args.correction_scale <= 1:
        raise ValueError('correction scale must be between zero and one')
    if args.correction_scale != 1 and not args.correction_head:
        raise ValueError('correction scale requires --correction-head')
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    args.output = args.output.resolve()
    args.checkpoint_dir = args.checkpoint_dir.resolve()
    import yaml
    frozen = yaml.safe_load((args.checkpoint_dir / 'parameters.yaml').read_text())
    offline = json.loads(args.offline_report.read_text())
    residual_params = None
    if args.fuse_residual_dir:
        residual_dir = args.fuse_residual_dir.resolve()
        residual_params = yaml.safe_load((residual_dir / 'parameters.yaml').read_text())
    layer = service_decoder_layer(args, frozen, offline, residual_params)
    source = decoder_source(UPSTREAM)
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_uuid
    os.environ['ACT_ACTION_DIM'] = '14'
    for key in ('NO_PROXY', 'no_proxy'):
        os.environ[key] = ','.join(filter(None, [os.environ.get(key, ''), '127.0.0.1', 'localhost']))
    sys.path[:0] = [str(UPSTREAM.parent), str(UPSTREAM / 'policy/ACT'), str(UPSTREAM)]
    import numpy as np
    import torch
    import torchvision
    import websockets
    from client_server.ws.model_server import PolicyServer, PolicyServerConfig
    from XPolicyLab.policy.ACT.model import Model

    result = {'ok': False, 'scope': 'real ACT bounded WebSocket diagnostic', 'max_actions': args.max_actions,
              'forward_events': [],
              'resets': 0, 'observation_updates': 0, 'action_requests': 0}
    started = time.perf_counter()
    try:
        if args.checkpoint != 'last' or frozen['scope'] != 'single demonstration fit':
            raise ValueError('expected final fixed92 policy')
        metadata = offline.get('metadata')
        if metadata:
            if metadata['parameters_sha256'] != digest(args.checkpoint_dir / 'parameters.yaml'):
                raise ValueError('configuration differs from offline analysis')
            stats_hash = metadata['stats_sha256']
        else:
            # Original fixed92 absolute-action report predates metadata.
            if frozen.get('action_representation', 'absolute') != 'absolute':
                raise ValueError('residual policy requires a matching offline report')
            stats_hash = '9845074db7e9c4330b7f6b6e099ef873c7f82cf55b055fed7b93551e0b0f96b9'
        if digest(args.checkpoint_dir / 'dataset_stats.pkl') != stats_hash:
            raise ValueError('stats differ from offline analysis')
        training_result = {'ok': bool(offline['last']['rows']), 'checkpoint_sha256': offline['last']['sha256']}
        # 上游ACT内部固定读取policy_last.ckpt；用本次输出内的链接绑定实际选中的权重。
        model_dir, checkpoint_name, checkpoint_hash = bind_checkpoint(
            args.checkpoint_dir, args.output, args.checkpoint, training_result)
        config = dict(frozen['model'])
        config.update(ckpt_dir=str(model_dir), device='cuda:0', temporal_agg=False,
                      env_cfg_type='arx_x5', action_type='joint', action_dim=14)
        horizon = args.execution_horizon
        if not 1 <= horizon <= config['chunk_size']:
            raise ValueError('execution horizon outside prediction chunk')
        representation = frozen.get('action_representation', 'absolute')
        if representation not in ('absolute', 'residual'):
            raise ValueError(representation)
        protocol = {'max_existing_gpu_mib': args.max_existing_gpu_mib, 'max_existing_gpu_utilization': args.max_existing_gpu_utilization, 'execution_horizon': horizon, 'action_representation': representation, 'checkpoint_name': checkpoint_name, 'checkpoint_sha256': checkpoint_hash,
                    'decoder_output_layer': layer, 'decoder_source': source,
                    'stats_sha256': digest(args.checkpoint_dir / 'dataset_stats.pkl'),
                    'max_actions': args.max_actions, 'model': config, 'gpu_uuid': args.gpu_uuid, 'cudnn_allow_tf32': False,
                    'matmul_allow_tf32': False, 'python': sys.version, 'torch': str(torch.__version__),
                    'torchvision': str(torchvision.__version__), 'websockets': websockets.__version__,
                    'xpolicylab_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=UPSTREAM, text=True).strip()}
        if args.correction_head:
            if args.fuse_residual_dir or representation != 'absolute' or horizon != 1:
                raise ValueError('correction head requires the per-step absolute policy')
            artifact = torch.load(args.correction_head, map_location='cpu', weights_only=True)
            training = json.loads((args.correction_head.parent/'result.json').read_text())
            head_hash = digest(args.correction_head)
            if (not training['ok'] or head_hash != training['head_sha256'] or
                    artifact['base_checkpoint_sha256'] != checkpoint_hash or
                    artifact['stats_sha256'] != protocol['stats_sha256'] or
                    artifact['architecture'] != [512,64,14] or artifact['activation'] != 'ReLU'):
                raise ValueError('incompatible correction head')
            protocol['correction_head_sha256'] = head_hash
            protocol['correction_scale'] = args.correction_scale
        residual_model = None
        if args.fuse_residual_dir:
            if representation != 'absolute' or horizon != 1:
                raise ValueError('fixed92 fusion requires an absolute primary and one action per forward')
            scan = json.loads((ROOT/'outputs/pusht/checks/fixed92_fusion_offline_v1/report.json').read_text())
            if (residual_params['action_representation'] != 'residual' or
                residual_params['data_sha256'] != frozen['data_sha256'] or
                residual_params['model']['camera_names'] != config['camera_names'] or
                residual_params['model']['chunk_size'] != config['chunk_size']):
                raise ValueError('incompatible residual policy')
            artifacts = {'absolute': {'checkpoint': checkpoint_hash, 'stats': protocol['stats_sha256']},
                         'residual': {'checkpoint': digest(residual_dir/'policy_last.ckpt'),
                                      'stats': digest(residual_dir/'dataset_stats.pkl')}}
            if artifacts != scan['models']:
                raise ValueError('fusion policies differ from offline scan')
            protocol['fusion'] = dict(absolute_weight=args.absolute_weight, artifacts=artifacts,
                                      residual_dir=str(residual_dir), decoder_output_layer=layer)
        local = None
        observer = None
        skills = None
        if args.local_head:
            from local_head import predict, terminal_xy, vision
            if not args.overlap_targets or args.absolute_weight != .75:
                raise ValueError('local head requires fixed 75/25 fusion with overlap')
            evidence = json.loads((args.local_head.parent/'report.json').read_text())
            if evidence['models'] != artifacts or evidence['head_sha256'] != digest(args.local_head):
                raise ValueError('local head binding mismatch')
            with np.load(args.local_head, allow_pickle=False) as archive:
                local = dict(archive)
            if 'push_bank' in local:
                from push_skill_policy import PushPolicy
                policy_cls = PushPolicy
                if args.recover_home:
                    if args.retract_yaw_gate or args.act_prior_scale != .15 or str(local["skill_mode"]) != "diverse":
                        raise ValueError("home recovery requires the original diverse pushing policy")
                    from home_recovery import RecoverableHomePolicy
                    policy_cls = RecoverableHomePolicy
                    protocol["recover_home"] = True
                skills = policy_cls(local, UPSTREAM.parent/'Assets/Robots/x5/X5A.urdf', args.compact_transit,
                                   act_prior_scale=args.act_prior_scale, retract_yaw_gate=args.retract_yaw_gate)
                protocol['act_prior_scale'] = args.act_prior_scale
                if args.first_push_probe:
                    if (args.max_actions != 200 or not args.evaluation or args.compact_transit
                            or args.retract_yaw_gate or args.recover_home or str(local["skill_mode"]) != "diverse"):
                        raise ValueError("first-push probe requires the bounded diverse policy")
                    protocol['first_push_probe'] = True
                protocol['retract_yaw_gate'] = args.retract_yaw_gate
                protocol['compact_transit'] = args.compact_transit
            elif 'retarget_weights' in local:
                from visual_retarget import VisualRetarget
                observer = VisualRetarget(local)
            protocol['local_head'] = evidence
        if (args.first_push_probe or args.act_prior_scale != .15 or args.retract_yaw_gate or args.recover_home) and skills is None:
            raise ValueError("push interventions require a skill bank")
        overlap_weights = (0.6, 0.3, 0.1)
        if args.overlap_targets:
            protocol['target_overlap_weights_newest_first'] = overlap_weights
        chunks = deque(maxlen=len(overlap_weights))
        limit_targets = args.arm_speed_limit is not None or args.arm_accel_limit is not None
        if limit_targets:
            if representation != 'absolute' or horizon != 1 or args.correction_head or args.fuse_residual_dir:
                raise ValueError('arm target limits require the per-step standalone absolute policy')
            for cap in (args.arm_speed_limit, args.arm_accel_limit):
                if cap is not None and not (np.isfinite(cap) and cap > 0):
                    raise ValueError('arm target limits must be positive finite numbers')
            protocol['arm_target_limits'] = dict(dt=0.04, speed=args.arm_speed_limit, acceleration=args.arm_accel_limit)
        tip = None
        if args.left_tip_xy_speed is not None:
            from tip_xy import TipXYLimit

            if (not np.isfinite(args.left_tip_xy_speed) or args.left_tip_xy_speed <= 0 or
                    horizon != 1 or representation != 'absolute' or args.correction_head or
                    args.fuse_residual_dir or limit_targets):
                raise ValueError('tip XY limit requires standalone per-step absolute ACT and a positive speed')
            urdf = UPSTREAM.parent / 'Assets/Robots/x5/X5A.urdf'
            tip = TipXYLimit(urdf, args.left_tip_xy_speed)
            protocol['left_tip_xy'] = dict(speed_mps=tip.speed, dt=tip.dt, link='link8',
                                           reference='previous commanded tip, initial observed open gripper',
                                           local_point_m=tip.face.tolist(), urdf_sha256=digest(urdf),
                                           mesh_sha256=digest(urdf.parent/'meshes/link8.STL'))
            shutil.copy2(Path(__file__).with_name('tip_xy.py'), args.output/'tip_xy.py')
        protocol['checkpoint_verification'] = 'fixed92 offline strict reload and inference'
        (args.output / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
        shutil.copy2(__file__, args.output / 'server_source.py')
        shutil.copy2(Path(__file__).with_name('fixed92_paths.py'), args.output / 'fixed92_paths.py')
        if not (Path(torch.hub.get_dir()) / 'checkpoints/resnet18-f37072fd.pth').is_file():
            raise FileNotFoundError('ResNet18 cache missing')
        torch.set_num_threads(4)
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        assert not torch.cuda.is_initialized()
        before = subprocess.check_output(['nvidia-smi', '-i', args.gpu_uuid,
            '--query-gpu=index,uuid,memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
        (args.output / 'gpu-before.txt').write_text(before)
        index, uuid, used, util = [v.strip() for v in before.strip().split(',')]
        if uuid != args.gpu_uuid or int(used) > args.max_existing_gpu_mib or int(util) > args.max_existing_gpu_utilization:
            raise RuntimeError(f'GPU not idle: {before}')
        result.update(gpu_uuid=uuid, physical_index=int(index))
        torch.cuda.set_device(0)
        torch.manual_seed(0)
        torch.cuda.reset_peak_memory_stats()
        model = Model(config)
        configure_decoder(model.model.policy.model, layer)
        model.model.query_frequency = horizon
        if args.fuse_residual_dir:
            residual_cfg = dict(config, ckpt_dir=str(residual_dir))
            residual_cfg.update({k: v for k,v in residual_params['model'].items() if k != 'ckpt_dir'})
            residual_model = Model(residual_cfg)
            configure_decoder(residual_model.model.policy.model, layer)
            residual_model.model.query_frequency = 1
        correction_event = {}
        if args.correction_head:
            head = torch.nn.Sequential(torch.nn.Linear(512,64), torch.nn.ReLU(), torch.nn.Linear(64,14))
            head.load_state_dict(artifact['head_state_dict'])
            head.cuda().eval().requires_grad_(False)

            def correct_output(module, inputs, output):
                correction = head(inputs[0])
                corrected = output + args.correction_scale * correction
                if not torch.isfinite(corrected).all():
                    raise ValueError('non-finite corrected action')
                correction_event.update(scale=args.correction_scale, base_norm=output[0,0].detach().cpu().tolist(),
                                        correction_norm=correction[0,0].detach().cpu().tolist())
                return corrected

            model.model.policy.model.action_head.register_forward_hook(correct_output)
        anchor = np.zeros(14, dtype=np.float32)
        original_post_process = model.model.post_process
        if representation == "residual":
            model.model.post_process = lambda value: original_post_process(value) + anchor

        def save_event(filename, row):
            with (args.output / filename).open('a') as file:
                file.write(json.dumps(row) + '\n')

        def on_forward(module, inputs):
            qpos, image = inputs[:2]
            anchor[:] = np.asarray(model.model.obs_cache["qpos"], dtype=np.float32)
            row = {'request_index': result['action_requests'] + 1,
                   'model_t': model.model.t,
                   'observation_sequence': result['observation_updates'],
                   'qpos_sha256': hashlib.sha256(qpos.detach().cpu().numpy().tobytes()).hexdigest(),
                   'image_sha256': hashlib.sha256(image.detach().cpu().numpy().tobytes()).hexdigest(),
                   'qpos_shape': list(qpos.shape), 'image_shape': list(image.shape)}
            result['forward_events'].append(row)
            save_event('forward_events.jsonl', row)

        # ACTPolicy覆写了__call__，因此在其内部实际DETRVAE模块上记录前向。
        model.model.policy.model.register_forward_pre_hook(on_forward)

        class RecordedPolicy:
            def __init__(self):
                self.previous_targets = {}
                self.previous_velocities = {}

            def limit_arm_targets(self, action):
                sent = dict(action)
                dt = protocol['arm_target_limits']['dt']
                for key in ('left_arm_joint_state', 'right_arm_joint_state'):
                    if key not in self.previous_targets:
                        self.previous_targets[key] = np.asarray(result['received_state'][key], dtype=float)
                        self.previous_velocities[key] = np.zeros_like(self.previous_targets[key])
                    previous = self.previous_targets[key]
                    velocity = (np.asarray(action[key]) - previous) / dt
                    if args.arm_speed_limit is not None:
                        velocity = np.clip(velocity, -args.arm_speed_limit, args.arm_speed_limit)
                    if args.arm_accel_limit is not None:
                        dv = args.arm_accel_limit * dt
                        velocity = np.clip(velocity, self.previous_velocities[key] - dv,
                                           self.previous_velocities[key] + dv)
                    self.previous_targets[key] = previous + dt * velocity
                    self.previous_velocities[key] = velocity
                    sent[key] = self.previous_targets[key].astype(np.float32)
                return sent

            def reset(self):
                result['resets'] += 1
                if skills is not None:
                    skills.reset()
                if observer is not None:
                    observer.reset()
                if tip is not None:
                    tip.reset()
                self.previous_targets.clear()
                self.previous_velocities.clear()
                chunks.clear()
                model.reset()
                if residual_model is not None:
                    residual_model.reset()

            def update_obs(self, obs):
                cameras = {}
                arrays = {}
                for name in config['camera_names']:
                    image = np.asarray(obs['vision'][name]['color'])
                    assert image.shape == (480, 640, 3) and image.dtype == np.uint8
                    cameras[name] = {'shape': list(image.shape), 'dtype': str(image.dtype),
                                     'sha256': hashlib.sha256(image.tobytes()).hexdigest()}
                    arrays[name] = image
                if local is not None:
                    if skills is not None:
                        skills.observe(model.model.t, arrays, obs['state'])
                    self.visual = vision(arrays)
                    if observer is not None:
                        self.offset, self.confidence = observer.update(
                            model.model.t, arrays, obs['state']['left_ee_pose'])
                result['received_cameras'] = cameras
                result['received_state'] = {key: np.asarray(value).tolist() for key, value in obs['state'].items()}
                result['observation_updates'] += 1
                sequence = result['observation_updates']
                save_event('observation_events.jsonl', {
                    'sequence': sequence, 'cameras': cameras, 'state': result['received_state']})
                if sequence == 1:
                    np.savez_compressed(args.output / 'received_observation.npz', **arrays)
                elif (sequence - 1) % horizon == 0:
                    np.savez_compressed(args.output / f'received_observation_{sequence:04d}.npz', **arrays)
                model.update_obs(obs)
                if residual_model is not None:
                    residual_model.model.update_obs(model.model.obs_cache)

            def get_action(self):
                if result['action_requests'] >= args.max_actions:
                    raise RuntimeError('bounded diagnostic action limit reached')
                t_before = model.model.t
                forwards_before = len(result['forward_events'])
                start = time.perf_counter()
                actions = model.get_action()
                torch.cuda.synchronize()
                assert len(actions) == 1
                result['actions'] = [{key: np.asarray(value).tolist() for key, value in action.items()} for action in actions]
                slot = t_before % horizon
                expected = model.model.all_actions[0, slot].detach().cpu().numpy()
                expected = expected * model.model.stats['action_std'] + model.model.stats['action_mean']
                if representation == "residual":
                    expected = expected + anchor
                packed = np.concatenate([np.asarray(actions[0][key]) for key in (
                    'left_arm_joint_state', 'left_ee_joint_state', 'right_arm_joint_state', 'right_ee_joint_state')])
                assert np.array_equal(expected, packed), 'returned action does not match cached slot'
                fresh = len(result['forward_events']) - forwards_before
                assert fresh == int(slot == 0), 'unexpected actual model forward count'
                result['action_requests'] += 1
                components = {}
                if residual_model is not None:
                    residual_target = np.asarray(residual_model.model.get_action()).reshape(14) + anchor
                    alpha = protocol['fusion']['absolute_weight']
                    combined = alpha * packed + (1 - alpha) * residual_target
                    if not np.isfinite(combined).all():
                        raise ValueError('non-finite fusion action')
                    components = dict(absolute=packed.tolist(), residual_absolute=residual_target.tolist())
                    if args.overlap_targets:
                        # Decode each prediction using the state at the time it was made.
                        def decode_prefix(policy):
                            raw = policy.all_actions[0, :len(overlap_weights)].detach().cpu().numpy()
                            return raw * policy.stats['action_std'] + policy.stats['action_mean']

                        chunk = alpha * decode_prefix(model.model) + (1-alpha) * (
                            decode_prefix(residual_model.model) + anchor)
                        np.testing.assert_allclose(chunk[0], combined, atol=1e-6, rtol=0)
                        if local is not None:
                            components['base_chunk_prefix'] = chunk.tolist()
                            offset = None
                            if observer is not None:
                                offset = self.offset
                                components['object_offset'] = offset.tolist()
                                components['pose_score'] = self.confidence
                                if 'terminal_maps' in local:
                                    components['terminal_xy'] = terminal_xy(local, offset).tolist()
                            if skills is not None:
                                if args.first_push_probe:
                                    previous = skills.phase
                                    skills.act_prior_scale = args.act_prior_scale if previous == "push" else 0.
                                chunk, components['push_skill'] = skills.targets(chunk)
                                if args.first_push_probe:
                                    info = components['push_skill']
                                    info['prior_applied_scale'] = skills.act_prior_scale
                                    if previous == "retract" and info["phase"] == "observe" and info["strokes"] == 1:
                                        (args.output/"first_retract_step").write_text(str(t_before+1))
                            else:
                                chunk, components['active_center'] = predict(local, anchor, chunk, self.visual, t_before, offset)
                        chunks.appendleft(chunk)
                        aligned = [past[age] for age, past in enumerate(chunks)]
                        combined = np.average(aligned, axis=0, weights=overlap_weights[:len(chunks)]).astype(np.float32)
                        if not np.isfinite(combined).all():
                            raise ValueError('non-finite overlap target')
                        components['fused_chunk_prefix'] = chunk.tolist()
                    keys = ('left_arm_joint_state','left_ee_joint_state','right_arm_joint_state','right_ee_joint_state')
                    actions = [dict(zip(keys, np.split(combined, [6,7,13])))]
                    result['actions'] = [{k: v.tolist() for k,v in actions[0].items()}]
                if tip is not None:
                    components['raw_action'] = result['actions'][0]
                    sent, components['tip_xy'] = tip.project(result['received_state'], actions[0])
                    actions = [sent]
                    result['actions'] = [{k: v.tolist() for k, v in sent.items()}]
                if limit_targets:
                    components['raw_action'] = result['actions'][0]
                    actions = [self.limit_arm_targets(actions[0])]
                    result['actions'] = [{k: v.tolist() for k,v in actions[0].items()}]
                result['inference_seconds'] = time.perf_counter() - start
                row = {'request_index': result['action_requests'], 'model_t_before': t_before,
                       'cached_slot': slot, 'actual_forwards_this_request': fresh,
                       'observation_sequence': result['observation_updates'],
                       'actions': result['actions'], 'cache_action_max_abs_error': float(np.max(np.abs(expected-packed))),
                       'seconds': result['inference_seconds']}
                if correction_event:
                    row['learned_correction'] = correction_event.copy()
                if components:
                    row['components'] = components
                save_event('action_events.jsonl', row)
                (args.output / 'prediction.json').write_text(json.dumps(result['actions'], indent=2) + '\n')
                print('ACTION_SERVED', result['action_requests'], 'slot', slot, 'forwards', fresh, flush=True)
                return actions

        async def serve():
            server = PolicyServer(RecordedPolicy(), PolicyServerConfig(host='127.0.0.1', port=0))
            stop = asyncio.Event()
            loop = asyncio.get_running_loop()
            for signum in (signal.SIGINT, signal.SIGTERM):
                loop.add_signal_handler(signum, stop.set)
            await server.start()
            (args.output / 'port.json').write_text(json.dumps({'url': server.url, 'pid': os.getpid()}) + '\n')
            print('READY', server.url, flush=True)
            try:
                await stop.wait()
            finally:
                await server.stop()

        asyncio.run(serve())
        result['ok'] = (result['resets'] == 1 and result['observation_updates'] == result['action_requests']
                        and (0 < result['action_requests'] <= args.max_actions if args.evaluation
                             else result['action_requests'] == args.max_actions)
                        and [e['request_index'] for e in result['forward_events']] == list(range(1, result['action_requests'] + 1, horizon)))
        result['peak_allocated_mib'] = torch.cuda.max_memory_allocated() / 1024**2
    except BaseException as exc:
        result['error'] = repr(exc)
        raise
    finally:
        result['elapsed_seconds'] = time.perf_counter() - started
        (args.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result, indent=2), flush=True)
    return 0 if result['ok'] else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    add_decoder_argument(parser)
    parser.add_argument('--fuse-residual-dir', type=Path, help='blend the absolute and residual policies')
    parser.add_argument('--overlap-targets', action='store_true', help='combine predictions for the same timestep from the last three observations')
    parser.add_argument('--absolute-weight', type=float, choices=(0.25, 0.5, 0.75), default=0.25)
    parser.add_argument('--left-tip-xy-speed', type=float, help='left link8 distal face XY target speed in m/s')
    parser.add_argument('--act-prior-scale', type=float, choices=(0., .15), default=.15)
    parser.add_argument('--first-push-probe', action='store_true')
    parser.add_argument('--recover-home', action='store_true', help='allow a wrist-confirmed replan from home in diverse mode')
    parser.add_argument('--retract-yaw-gate', action='store_true', help='require near-center yaw alignment before early retract in diverse mode')
    parser.add_argument('--compact-transit', action='store_true', help='shorten free-space transit between learned pushes')
    parser.add_argument('--local-head', type=Path, help='trained observation-conditioned fusion readout')
    parser.add_argument('--arm-speed-limit', type=float, help='maximum per-joint target speed in rad/s')
    parser.add_argument('--arm-accel-limit', type=float, help='maximum per-joint target acceleration in rad/s²')
    parser.add_argument('--correction-scale', type=float, default=1.0, help='fraction of the learned correction to apply (0 to 1)')
    parser.add_argument('--correction-head', type=Path, help='apply a frozen-feature correction before action denormalization')
    parser.add_argument('--offline-report', type=Path, default=ROOT/'outputs/pusht/fixed92_recipe/offline.json')
    parser.add_argument('--checkpoint-dir', type=Path, required=True)
    parser.add_argument('--checkpoint', choices=('best', 'last'), default='last',
                        help='select training checkpoint; last preserves diagnostic runs')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu-uuid', required=True)
    parser.add_argument("--max-existing-gpu-mib", type=int, default=9)
    parser.add_argument("--max-existing-gpu-utilization", type=int, default=0)
    parser.add_argument('--max-actions', type=int, default=1)
    parser.add_argument('--execution-horizon', type=int, default=50)
    parser.add_argument('--evaluation', action='store_true', help='allow up to 1500 actions and native early termination')
    raise SystemExit(main(parser.parse_args()))
