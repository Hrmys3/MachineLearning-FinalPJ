"""项目配置读取与基本约束，无仿真/GPU依赖。"""
from copy import deepcopy
from pathlib import Path
import runpy
import math

import yaml

DEFAULT_CONFIG = Path('configs/lift/default.yaml')
DECODER_OUTPUT_LAYERS = (0, -1)


def add_decoder_argument(parser, *, evaluating=False, default=None):
    help_text = ('要求输出层与权重一致，省略时按 eval.decoder_output_layer 校验'
                 if evaluating else '动作头读取首层 0 或末层 -1')
    parser.add_argument('--decoder-output-layer', type=int, choices=DECODER_OUTPUT_LAYERS,
                        default=default, help=help_text)


def _validate_decoder_layer(layer):
    if type(layer) is not int or layer not in DECODER_OUTPUT_LAYERS:
        raise ValueError('decoder_output_layer 须为整数 0（首层）或 -1（末层）')


def set_training_decoder(config, override):
    layer = config['model']['decoder_output_layer'] if override is None else override
    _validate_decoder_layer(layer)
    expected = config['eval']['decoder_output_layer']
    if expected is not None and layer != expected:
        raise ValueError('本次训练的输出层与 eval.decoder_output_layer 冲突，自动跟随权重请设为 null')
    config['model']['decoder_output_layer'] = layer


def checkpoint_decoder_layer(checkpoint, expected=None):
    """同形状的参数无法区分输出层。本项目早期 Lift 权重未记录该字段，固定使用首层。"""
    records = (checkpoint, checkpoint.get('model_args', {}), checkpoint.get('parameters', {}).get('model', {}))
    layers = [record['decoder_output_layer'] for record in records if 'decoder_output_layer' in record]
    for layer in layers:
        _validate_decoder_layer(layer)
    actual = layers[0] if layers else 0
    if any(layer != actual for layer in layers):
        raise ValueError('checkpoint 内部 decoder_output_layer 记录不一致')
    if expected is not None:
        _validate_decoder_layer(expected)
        if expected != actual:
            raise ValueError(f'decoder_output_layer 冲突，评测要求 {expected}，checkpoint 使用 {actual}')
    return actual


class _ConfigLoader(yaml.SafeLoader):
    """拒绝同层重复键，避免 PyYAML 默认保留最后一次赋值。"""

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key_node, _ in node.value:
            key = ('<<' if key_node.tag == 'tag:yaml.org,2002:merge'
                   else self.construct_object(key_node, deep=deep))
            if not isinstance(key, str):
                raise ValueError(f'YAML 第 {key_node.start_mark.line + 1} 行的配置键须为字符串')
            if key in seen:
                raise ValueError(f'YAML 第 {key_node.start_mark.line + 1} 行存在重复键 {key!r}')
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def set_training_output(config, output):
    """新训练及其参数副本始终对应本次产出的模型，不继承输入文件的旧权重。"""
    if not isinstance(output, (str, Path)) or not str(output).strip():
        raise ValueError('train.output 须为非空的目录路径')
    config['train']['output'] = str(output)
    config['eval']['checkpoint'] = str(Path(output) / 'checkpoint.pt')


def load_config(path=DEFAULT_CONFIG):
    path = Path(path)
    if path.suffix.lower() in {'.yaml', '.yml'}:
        config = yaml.load(path.read_text(), Loader=_ConfigLoader)
        if not isinstance(config, dict):
            raise ValueError('YAML配置顶层必须是映射')
    elif path.suffix.lower() == '.py':
        # 保留旧实验parameters.py兼容；只加载本地可信配置。
        config = deepcopy(runpy.run_path(str(path))['CONFIG'])
    else:
        raise ValueError('配置仅支持.yaml、.yml或历史.py快照')
    defaults = {
        'model': {'decoder_output_layer': 0},
        'performance': {'timing_enabled': True, 'cuda_events': False, 'hardware_monitor_enabled': False,
                        'hardware_sample_seconds': 1.0, 'warmup_updates': 20,
                        'profiler_enabled': False, 'profiler_active_steps': 5, 'torch_threads': None},
        'train': {'num_workers': 0, 'pin_memory': False, 'persistent_workers': False,
                  'prefetch_factor': 2, 'cache_mode': 'none', 'non_blocking_transfer': False,
                  'precision': 'fp32', 'compile_model': False},
        'eval': {'precision': 'fp32', 'inference_mode': False, 'compile_model': False,
                 'num_workers': 1, 'episodes_per_worker': 1, 'episode_limit': None,
                 'episode_ids': None, 'phase_diagnostics': False, 'decoder_output_layer': None,
                 'temporal_ensemble': False, 'temporal_ensemble_window': 10,
                 'temporal_ensemble_m': 0.01, 'temporal_ensemble_gripper': 'average'},
        'video': {'save_rollout': True, 'frame_stride': 1, 'auto_make_grids': True},
    }
    for group, values in defaults.items():
        for key, value in values.items():
            config.setdefault(group, {}).setdefault(key, value)
    e, r, m, t = (config[k] for k in ['eval', 'random_set', 'model', 'train'])
    _validate_decoder_layer(m['decoder_output_layer'])
    if e['decoder_output_layer'] is not None:
        _validate_decoder_layer(e['decoder_output_layer'])
    if e.get('checkpoint') is None:
        set_training_output(config, t['output'])
    elif isinstance(e['checkpoint'], Path):
        e['checkpoint'] = str(e['checkpoint'])
    if not isinstance(e['checkpoint'], str) or not e['checkpoint'].strip():
        raise ValueError('eval.checkpoint 须为权重路径或 null')
    validate_diagnostics(e)
    validate_temporal_ensemble(e)
    if e['control_freq'] != 20:
        raise ValueError('当前PH动作语义只验证20Hz，禁止直接修改control_freq')
    for value in [r['count'], e['steps'], e['execution_horizon'], e['hold_trigger_steps'],
                  e['metric_confirmation_steps'], m['chunk_size'], t['updates'], t['batch_size']]:
        if not isinstance(value, int) or value <= 0:
            raise ValueError('数量与步数必须为正整数')
    if e['initial_states'] not in ['random', 'valid', 'heldout'] or e['policy'] not in ['act', 'act_hold']:
        raise ValueError('未知初始化或策略')
    hold_steps = round(e['metric_hold_seconds'] * e['control_freq'])
    if e['metric_hold_seconds'] <= 0 or abs(hold_steps - e['metric_hold_seconds'] * 20) > 1e-9:
        raise ValueError('保持时长须对应整数控制步')
    if e['metric_confirmation_steps'] > hold_steps or e['steps'] < hold_steps:
        raise ValueError('确认步数不能超过保持要求，评测不能少于保持要求')
    if e['hold_trigger_height'] <= 0 or min(e['hold_position_gain'], e['hold_rotation_gain']) <= 0:
        raise ValueError('高度与保持增益必须为正数')
    positive = [e['hold_trigger_height'], e['hold_position_gain'], e['hold_rotation_gain'],
                t['lr'], t['lr_backbone'], t['gradient_clip'],
                m['hidden_dim'], m['dim_feedforward'], m['enc_layers'], m['dec_layers'], m['nheads'],
                *m['image_size']]
    if any(not math.isfinite(v) or v <= 0 for v in positive):
        raise ValueError('学习率、梯度裁剪、网络维度、图像尺寸及保持参数必须为正有限数值')
    if not 0 <= m['dropout'] < 1 or min(t['weight_decay'], t['kl_weight']) < 0:
        raise ValueError('dropout须在[0,1)，正则权重不能为负')
    if t['budget'] not in [20, 50] or m['hidden_dim'] % m['nheads']:
        raise ValueError('预算只支持20/50，hidden_dim须能被nheads整除')
    integers = [t['num_workers'], t['prefetch_factor'], e['num_workers'], e['episodes_per_worker'],
                config['video']['frame_stride'], config['performance']['warmup_updates'],
                config['performance']['profiler_active_steps']]
    if any(not isinstance(value, int) or isinstance(value, bool) for value in integers):
        raise ValueError('worker、预取、抽帧和预热步数必须是整数')
    if t['num_workers'] < 0 or t['prefetch_factor'] < 1:
        raise ValueError('DataLoader worker数不得为负，prefetch_factor须为正')
    if t['persistent_workers'] and t['num_workers'] == 0:
        raise ValueError('persistent_workers要求num_workers>0')
    if t['cache_mode'] not in ['none', 'raw_ram', 'processed_ram']:
        raise ValueError('未知cache_mode')
    if t['cache_mode'] != 'none' and t['num_workers'] > 0:
        raise ValueError('内存缓存先配合num_workers=0使用，避免多进程复制缓存')
    if any(group['precision'] not in ['fp32', 'amp_fp16', 'amp_bf16'] for group in [t, e]):
        raise ValueError('未知数值精度')
    if e['num_workers'] < 1 or e['episodes_per_worker'] < 1 or config['video']['frame_stride'] < 1:
        raise ValueError('评测worker数、每worker轮数和视频步长必须为正')
    if e['episode_limit'] is not None and (not isinstance(e['episode_limit'], int) or e['episode_limit'] < 1):
        raise ValueError('episode_limit须为正整数或null')
    perf = config['performance']
    if perf['hardware_sample_seconds'] <= 0 or perf['warmup_updates'] < 0 or perf['profiler_active_steps'] < 1:
        raise ValueError('性能采样配置无效')
    if perf['torch_threads'] is not None and (not isinstance(perf['torch_threads'], int) or perf['torch_threads'] < 1):
        raise ValueError('torch_threads须为正整数或null')
    return config


def validate_temporal_ensemble(settings):
    window = settings['temporal_ensemble_window']
    decay = settings['temporal_ensemble_m']
    if not isinstance(settings['temporal_ensemble'], bool):
        raise ValueError('temporal_ensemble 须为布尔值')
    if type(window) is not int or window < 1:
        raise ValueError('temporal_ensemble_window 须为正整数')
    if type(decay) not in (float, int) or not math.isfinite(decay) or decay < 0:
        raise ValueError('temporal_ensemble_m 须为非负有限数值')
    if settings['temporal_ensemble_gripper'] not in ('average', 'latest'):
        raise ValueError('temporal_ensemble_gripper 须为 average 或 latest')


def validate_diagnostics(settings):
    ids = settings['episode_ids']
    if not isinstance(settings['phase_diagnostics'], bool):
        raise ValueError('phase_diagnostics须为布尔值')
    if ids is not None:
        if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids):
            raise ValueError('episode_ids须为非空、不重复的非负整数列表')
        if settings['episode_limit'] is not None:
            raise ValueError('episode_ids不能与episode_limit同时使用')
