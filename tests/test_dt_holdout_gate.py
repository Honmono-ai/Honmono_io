"""Holdout secrecy and separate gate subset (D6/D16)."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from honmono.core.lanes import Lane
from honmono.dt.holdout import gate_batches_for_validator, load_sealed_holdout_items


def test_holdout_requires_secret_without_synthetic(monkeypatch):
    monkeypatch.delenv("HONMONO_DT_HOLDOUT_SECRET", raising=False)
    monkeypatch.delenv("HONMONO_TESTSET_SEED", raising=False)
    monkeypatch.setenv("HONMONO_DT_ALLOW_SYNTHETIC", "0")
    import honmono.dt.holdout as holdout_mod

    monkeypatch.setattr(holdout_mod, "DT_HOLDOUT_SECRET", "")
    try:
        load_sealed_holdout_items(Lane.SCAN, round_index=0)
        raised = False
    except FileNotFoundError:
        raised = True
    assert raised


def test_gate_batches_use_separate_rotation(tmp_path: Path, monkeypatch):
    root = tmp_path / "holdout"
    for i, forged in enumerate((False, True, False, True)):
        folder = root / "scan" / ("forged" if forged else "authentic")
        folder.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 32), (20, 20, 20) if forged else (200, 200, 200)).save(
            folder / f"{i}.jpg"
        )
    monkeypatch.setenv("HONMONO_DT_ALLOW_SYNTHETIC", "0")
    import honmono.dt.constants as const_mod
    import honmono.dt.holdout as holdout_mod

    monkeypatch.setattr(const_mod, "DT_HOLDOUT_ROOT", str(root))
    monkeypatch.setattr(const_mod, "DT_HOLDOUT_SECRET", "gate-secret")
    monkeypatch.setattr(const_mod, "DT_HOLDOUT_N", 2)
    monkeypatch.setattr(holdout_mod, "DT_HOLDOUT_ROOT", str(root))
    monkeypatch.setattr(holdout_mod, "DT_HOLDOUT_SECRET", "gate-secret")
    monkeypatch.setattr(holdout_mod, "DT_HOLDOUT_N", 2)

    score_items = load_sealed_holdout_items(Lane.SCAN, round_index=0)
    gate_items = load_sealed_holdout_items(Lane.SCAN, round_index=1_000_003)
    assert score_items and gate_items
    gate = gate_batches_for_validator(
        Lane.SCAN, round_index=0, allow_synthetic=False, size=32, batch_size=1,
    )
    assert gate
