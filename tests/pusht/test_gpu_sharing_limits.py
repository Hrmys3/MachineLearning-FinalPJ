"""Explicit sharing authorization must not weaken the default GPU guard."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('pusht_gpu_guard', ROOT / 'scripts/pusht/checks/check_act_eval_link.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_explicit_sharing_and_default_guard(tmp_path, monkeypatch):
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    monkeypatch.setattr(module.subprocess, 'check_output', lambda *a, **kw: '0, GPU-test, 1083, 38\n')
    args = SimpleNamespace(output=tmp_path, device_id=0, gpu_uuid='GPU-test')
    with pytest.raises(ValueError):
        module.check_gpu(args)
    args.max_existing_gpu_mib = 1536
    args.max_existing_gpu_utilization = 100
    module.check_gpu(args)
    args.max_existing_gpu_mib = 1000
    with pytest.raises(ValueError):
        module.check_gpu(args)
    args.max_existing_gpu_mib = 1536
    args.gpu_uuid = 'GPU-wrong'
    with pytest.raises(ValueError):
        module.check_gpu(args)
