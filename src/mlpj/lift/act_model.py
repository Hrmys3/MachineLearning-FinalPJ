"""统一构造 Lift 的 ACT，确保训练和推理读取同一 Decoder 层。"""
from argparse import Namespace
from pathlib import Path
import sys

from mlpj.common.paths import PROJECT_ROOT
from mlpj.lift.config import checkpoint_decoder_layer

_root = PROJECT_ROOT / 'third_party/lift/act_lift'
sys.path[:0] = [str(_root / 'detr'), str(_root)]
from detr import models
from detr.main import get_args_parser as get_args_parser


def build_lift_model(args):
    if not Path(models.__file__).resolve().is_relative_to(_root.resolve()):
        raise RuntimeError('当前进程已导入其他版本的 detr，请使用独立 Python 进程运行 Lift')
    model = models.build_ACT_model(args)
    if getattr(model, 'decoder_output_layer', None) != args.decoder_output_layer:
        raise RuntimeError('Lift ACT 源码未应用指定的 decoder_output_layer，请核对适配版本')
    return model


def model_from_checkpoint(checkpoint, expected_layer=None):
    layer = checkpoint_decoder_layer(checkpoint, expected_layer)
    args = Namespace(**checkpoint['model_args'])
    args.decoder_output_layer = layer
    model = build_lift_model(args)
    model.load_state_dict(checkpoint['model'])
    return model
