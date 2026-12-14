"""Push-T ACT 的输出层与训练来源。静态检查无需导入 torch 或仿真框架。"""

import hashlib
import inspect
import json
from pathlib import Path
import warnings

from mlpj.common.paths import PROJECT_ROOT
from mlpj.common.preflight import checkout_head

DEFAULT_CONFIG = PROJECT_ROOT / "configs/pusht/default.yaml"
XPOLICYLAB_HEAD = "5d0be1499634d3176258c8f2e31f5fe816497b0a"
# 固定子模块原版和仅应用 env/pusht/xpolicylab-act-final-layer.patch 的版本。
_VAE_LAYERS = {
    "292e0e78997941ab8a8c592ffb3f88960e5971ffb0f621b9ff02fb942db45306": 0,
    "9b0fdc9f7af3dbefa31a9bb668cf7a905bd8274ad4413205353d52454aa60226": -1,
}
_TRANSFORMER = "837506820a3c564896d9d694681b9a803c14e6ec30081ec9336f493158c06f4b"
_DIFF_LAYERS = {
    hashlib.sha256(b"").hexdigest(): 0,
    "0b6402c873be78937a9d86ffff9e85281c696c10c666964b273384a06d92b411": -1,
}


def add_decoder_argument(parser, *, training=False):
    default = None
    if training:
        import yaml

        try:
            config = yaml.safe_load(DEFAULT_CONFIG.read_text())
            default = _layer(config["model"]["decoder_output_layer"])
        except (OSError, LookupError, TypeError, ValueError, yaml.YAMLError) as exc:
            parser.error(f"invalid {DEFAULT_CONFIG}: {exc}")
    parser.add_argument(
        "--decoder-output-layer", type=int, choices=(0, -1),
        default=default,
        help=f"ACT Decoder 输出层，0 首层，-1 末层，默认 {default}" if training else
             "核对训练时使用的 Decoder 输出层，默认从训练目录读取",
    )


def _layer(value):
    if type(value) is not int or value not in (0, -1):
        raise ValueError(f"decoder_output_layer must be 0 or -1, got {value!r}")
    return value


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_source(vae, transformer):
    if vae not in _VAE_LAYERS or transformer != _TRANSFORMER:
        raise ValueError("unknown XPolicyLab Decoder source; check the pinned submodule and local changes")
    return {"detr_vae_sha256": vae, "transformer_sha256": transformer,
            "native_output_layer": _VAE_LAYERS[vae]}


def decoder_source(upstream):
    models = upstream / "policy/ACT/detr/models"
    return _check_source(_digest(models / "detr_vae.py"), _digest(models / "transformer.py"))


def pinned_revision(upstream):
    head = checkout_head(upstream)
    if head != XPOLICYLAB_HEAD:
        raise ValueError(f"unexpected XPolicyLab revision {head}, expected {XPOLICYLAB_HEAD}")
    return head


def configure_decoder(network, layer):
    """仅给当前 DETRVAE 实例选层，保持上游参数名、权重和两个输出头不变。"""
    layer = _layer(layer)
    transformer = network.transformer
    # 核对 Python 实际载入的实现，防止同名 detr 包被其他任务抢先导入。
    _check_source(_digest(Path(inspect.getfile(type(network)))),
                  _digest(Path(inspect.getfile(type(transformer)))))
    if hasattr(transformer, "_pusht_output_layer"):
        if transformer._pusht_output_layer != layer:
            raise ValueError("Decoder output layer already configured differently")
        return
    decoder = transformer.decoder
    depth = len(decoder.layers)
    if not decoder.return_intermediate and depth > 1 and layer == 0:
        raise ValueError("first Decoder layer requires intermediate outputs")
    expected = depth if decoder.return_intermediate else 1

    def select(_module, _inputs, output):
        if output.ndim != 4 or output.shape[0] != expected:
            raise RuntimeError(f"expected {expected} Decoder outputs [layers, batch, queries, hidden]")
        # 原版读取 [0]，历史补丁读取 [-1]。两者都只能读到本次选出的同一层。
        return output[layer].unsqueeze(0)

    transformer.register_forward_hook(select)
    transformer._pusht_output_layer = layer


def training_layer(run_dir, parameters, requested=None):
    """新训练以显式层为准。旧训练只能从固定版本的已知差异还原。"""
    if requested is not None:
        _layer(requested)
    if parameters.get("xpolicylab_head", XPOLICYLAB_HEAD) != XPOLICYLAB_HEAD:
        raise ValueError("unexpected training XPolicyLab revision")
    source = parameters.get("decoder_source")
    if source is not None:
        if (not isinstance(source, dict) or
                source != _check_source(source.get("detr_vae_sha256"), source.get("transformer_sha256"))):
            raise ValueError("invalid training Decoder source")
        if "decoder_output_layer" not in parameters:
            raise ValueError("missing decoder_output_layer in training parameters")
    diff = run_dir / "sources/xpolicylab.diff"
    digest = parameters.get("xpolicylab_diff_sha256")
    if diff.is_file():
        actual = _digest(diff)
        if digest is not None and actual != digest:
            raise ValueError("training XPolicyLab diff differs from recorded SHA-256")
        digest = actual
    if "decoder_output_layer" in parameters:
        layer = _layer(parameters["decoder_output_layer"])
    elif digest is not None:
        if digest not in _DIFF_LAYERS or "xpolicylab_head" not in parameters:
            raise ValueError("unknown legacy XPolicyLab diff or missing revision; verify training sources")
        layer = _DIFF_LAYERS[digest]
    elif requested is not None:
        warnings.warn("No recorded Decoder layer for legacy weights; using explicit declaration", stacklevel=2)
        layer = requested
    else:
        raise ValueError("missing training Decoder evidence; verify old weights and declare --decoder-output-layer")
    if requested is not None and requested != layer:
        raise ValueError(f"decoder_output_layer mismatch: trained with {layer}, requested {requested}")
    return layer


def verify_training(run_dir, parameters, result, requested):
    """绑定正式或短训练的参数和统计量。旧结果未保存这些散列。"""
    layer = training_layer(run_dir, parameters, requested)
    if "decoder_output_layer" in parameters or "decoder_output_layer" in result:
        if parameters.get("source_sha256", {}).get("decoder.py") != _digest(Path(__file__)):
            raise ValueError("Decoder selector source differs from training")
        if (_layer(result.get("decoder_output_layer")) != layer or
                result.get("parameters_sha256") != _digest(run_dir / "parameters.yaml") or
                result.get("stats_sha256") != _digest(run_dir / "dataset_stats.pkl")):
            raise ValueError("Decoder layer, training parameters or stats differ from result.json")
    return layer


def audit_layer(run_dir, parameters, requested):
    """已完成训练的 best 使用正式校验，训练中的诊断仍可读取当前快照。"""
    result_path = run_dir / "result.json"
    if not result_path.is_file():
        return training_layer(run_dir, parameters, requested)
    result = json.loads(result_path.read_text())
    layer = verify_training(run_dir, parameters, result, requested)
    if "decoder_output_layer" in result or "best_checkpoint_sha256" in result:
        if result.get("best_checkpoint_sha256") != _digest(run_dir / "policy_best.ckpt"):
            raise ValueError("best checkpoint differs from training result")
    return layer
