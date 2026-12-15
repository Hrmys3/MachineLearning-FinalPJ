"""无需 CUDA、示范或大权重即可检查 Push-T 的 Decoder 绑定。"""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import yaml

from mlpj.pusht import decoder
from mlpj.pusht import policy_server
from mlpj.pusht.policy_server import bind_checkpoint

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "third_party/pusht/RoboDojo/XPolicyLab"
PATCH = ROOT / "env/pusht/xpolicylab-act-final-layer.patch"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_training_yaml_is_independent_of_checkpoint_selection(tmp_path, monkeypatch):
    config = tmp_path / "default.yaml"
    monkeypatch.setattr(decoder, "DEFAULT_CONFIG", config)
    config.write_text("model:\n  decoder_output_layer: 0\n")
    parser = ArgumentParser()
    decoder.add_decoder_argument(parser, training=True)
    assert parser.parse_args([]).decoder_output_layer == 0
    assert parser.parse_args(["--decoder-output-layer", "-1"]).decoder_output_layer == -1
    config.write_text("model:\n  decoder_output_layer: false\n")
    with pytest.raises(SystemExit):
        decoder.add_decoder_argument(ArgumentParser(), training=True)
    inference = ArgumentParser()
    decoder.add_decoder_argument(inference)
    assert inference.parse_args([]).decoder_output_layer is None


def test_server_refuses_wrong_layer_before_model_import(tmp_path):
    (tmp_path / "parameters.yaml").write_text("decoder_output_layer: -1\n")
    (tmp_path / "result.json").write_text('{"ok": true}')
    server = tmp_path / "server"
    result = subprocess.run(
        [sys.executable, "scripts/pusht/checks/serve_act_policy.py", "--gpu-uuid", "unused",
         "--output", str(server), "--checkpoint-dir", str(tmp_path), "--decoder-output-layer", "0"],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "decoder_output_layer mismatch" in json.loads((server / "result.json").read_text())["error"]
    assert not (server / "model_binding").exists()


def test_legacy_sources_and_requested_layer(tmp_path):
    params = {"xpolicylab_head": decoder.XPOLICYLAB_HEAD}
    diff = tmp_path / "sources/xpolicylab.diff"
    diff.parent.mkdir()
    diff.write_bytes(b"")
    assert decoder.training_layer(tmp_path, params) == 0
    shutil.copyfile(PATCH, diff)
    assert decoder.training_layer(tmp_path, params) == -1
    with pytest.raises(ValueError, match="mismatch"):
        decoder.training_layer(tmp_path, params, 0)
    with pytest.raises(ValueError, match="revision"):
        decoder.training_layer(tmp_path, {**params, "xpolicylab_head": "unknown"})
    recorded = sha(diff)
    diff.write_bytes(b"unknown change")
    with pytest.raises(ValueError, match="SHA-256"):
        decoder.training_layer(tmp_path, {**params, "xpolicylab_diff_sha256": recorded})
    with pytest.raises(ValueError, match="unknown legacy"):
        decoder.training_layer(tmp_path, params, -1)


def test_missing_metadata_needs_declaration(tmp_path):
    with pytest.raises(ValueError, match="declare"):
        decoder.training_layer(tmp_path, {})
    with pytest.warns(UserWarning, match="explicit declaration"):
        assert decoder.training_layer(tmp_path, {}, 0) == 0
    for value in (True, -1.0, "0", None, 1):
        with pytest.raises(ValueError, match="decoder_output_layer"):
            decoder.training_layer(tmp_path, {"decoder_output_layer": value})


@pytest.mark.skipif(not (UPSTREAM / "policy/ACT").is_dir(), reason="requires pinned XPolicyLab")
def test_native_and_patched_sources(tmp_path):
    models = Path("policy/ACT/detr/models")
    (tmp_path / models).mkdir(parents=True)
    for name in ("detr_vae.py", "transformer.py"):
        target = models / name
        data = subprocess.check_output(["git", "show", f"HEAD:{target}"], cwd=UPSTREAM)
        (tmp_path / target).write_bytes(data)
    assert decoder.decoder_source(tmp_path)["native_output_layer"] == 0
    subprocess.run(["git", "apply", str(PATCH)], cwd=tmp_path, check=True)
    source = decoder.decoder_source(tmp_path)
    assert source["native_output_layer"] == -1
    # 在历史补丁检出上也能显式训练首层，冻结的有效层优先于原生下标。
    params = {"decoder_output_layer": 0, "decoder_source": source}
    assert decoder.training_layer(tmp_path, params) == 0
    (tmp_path / models / "transformer.py").write_text("changed")
    with pytest.raises(ValueError, match="source"):
        decoder.decoder_source(tmp_path)
    source["detr_vae_sha256"] = "unknown"
    with pytest.raises(ValueError, match="source"):
        decoder.training_layer(tmp_path, params)


def test_new_training_artifacts_and_best_binding(tmp_path):
    for name in ("policy_best.ckpt", "policy_last.ckpt", "dataset_stats.pkl"):
        (tmp_path / name).write_text(name)
    params = {"decoder_output_layer": -1, "source_sha256": {"decoder.py": sha(Path(decoder.__file__))}}
    frozen = tmp_path / "parameters.yaml"
    frozen.write_text(yaml.safe_dump(params))
    result = {"ok": True, "best_update": 1, "decoder_output_layer": -1,
              "parameters_sha256": sha(frozen), "stats_sha256": sha(tmp_path / "dataset_stats.pkl"),
              "checkpoint_sha256": sha(tmp_path / "policy_last.ckpt"),
              "best_checkpoint_sha256": sha(tmp_path / "policy_best.ckpt")}
    (tmp_path / "result.json").write_text(json.dumps(result))
    assert decoder.audit_layer(tmp_path, params, None) == -1
    bound, _, _ = bind_checkpoint(tmp_path, tmp_path, "best", result)
    assert (bound / "policy_last.ckpt").read_text() == "policy_best.ckpt"
    with pytest.raises(ValueError, match="source"):
        decoder.verify_training(tmp_path, {**params, "source_sha256": {}}, result, None)
    with pytest.raises(ValueError, match="result.json"):
        decoder.verify_training(tmp_path, params, {**result, "decoder_output_layer": 0}, None)
    (tmp_path / "policy_best.ckpt").write_text("other weights")
    with pytest.raises(ValueError, match="best checkpoint"):
        bind_checkpoint(tmp_path, tmp_path, "best", result)
    with pytest.raises(ValueError, match="best checkpoint"):
        decoder.audit_layer(tmp_path, params, -1)
    frozen.write_text("decoder_output_layer: 0")
    with pytest.raises(ValueError, match="result.json"):
        decoder.verify_training(tmp_path, params, result, None)


def test_service_snapshot_keeps_entry_and_implementation(tmp_path):
    policy_server.snapshot_sources(tmp_path)
    for name, source in (
        ("server_source.py", policy_server.SERVER_ENTRY),
        ("policy_server.py", Path(policy_server.__file__)),
        ("decoder.py", Path(decoder.__file__)),
    ):
        assert (tmp_path / name).read_bytes() == source.read_bytes()


@pytest.mark.parametrize("evaluation,limit", [(False, 51), (True, 600)])
def test_service_rejects_overlong_episode_before_creating_output(tmp_path, evaluation, limit):
    from argparse import Namespace

    output = tmp_path / "service"
    args = Namespace(output=output, evaluation=evaluation, max_actions=limit + 1,
                     max_existing_gpu_mib=9, max_existing_gpu_utilization=0)
    with pytest.raises(ValueError, match="max-actions"):
        policy_server.run_server(args)
    assert not output.exists()
