"""训练入口、实现和继续训练时的来源约束。"""

import hashlib
from pathlib import Path

import pytest

from mlpj.pusht import trainer


def test_snapshot_contains_both_entry_and_training_code(tmp_path):
    split = trainer.ROOT / "configs/pusht/splits_v1.json"
    hashes = trainer.snapshot_sources(tmp_path, split)
    for source in (
        trainer.TRAIN_ENTRY,
        Path(trainer.__file__),
        split,
        Path(trainer.__file__).with_name("decoder.py"),
    ):
        assert (tmp_path / "sources" / source.name).read_bytes() == source.read_bytes()
        assert hashes[source.name] == hashlib.sha256(source.read_bytes()).hexdigest()


def test_resume_rejects_changed_or_missing_training_source(tmp_path):
    hashes = trainer.snapshot_sources(tmp_path, trainer.ROOT / "configs/pusht/splits_v1.json")
    current = dict.fromkeys(trainer.RESUME_KEYS, "unchanged")
    current.update(source_sha256=hashes, model={"ckpt_dir": "new"})
    prior = {**current, "model": {"ckpt_dir": "previous"}}
    trainer.validate_resume(prior, current)
    for name in ("trainer.py", "train_act.py"):
        changed = {**hashes, name: "changed"}
        for snapshot in (changed, {k: v for k, v in hashes.items() if k != name}):
            with pytest.raises(ValueError, match="source_sha256"):
                trainer.validate_resume({**prior, "source_sha256": snapshot}, current)
