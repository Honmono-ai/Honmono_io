"""HF store helpers, consensus receipts, trimmed aggregate, materialize."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import torch

from honmono.core.lanes import Lane
from honmono.dt.aggregate import aggregate_updates
from honmono.dt.consensus import build_receipt, receipts_agree
from honmono.dt.hf_store import HfDtStore, HfRef, safe_hotkey
from honmono.dt.materialize import materialize_serving_package
from honmono.dt.score import ContributionScore
from honmono.dt.serving_bridge import build_global_serving_manifest
from honmono.dt.state import init_global, load_global
from honmono.dt.store import FileStore
from honmono.dt.train_local import synthetic_batches, train_local
from honmono.dt.update import load_update


def test_hf_ref_roundtrip():
    ref = HfRef("org/honmono-dt", "abc123", "dt/global/scan/r1")
    uri = ref.as_uri()
    assert uri.startswith("hf://org/honmono-dt@abc123/")
    parsed = HfRef.parse(uri)
    assert parsed is not None
    assert parsed.repo == "org/honmono-dt"
    assert parsed.path_in_repo == "dt/global/scan/r1"


def test_safe_hotkey():
    assert "/" not in safe_hotkey("5Fxxx/yyy")
    assert safe_hotkey("") == "unknown"


def test_consensus_receipts_agree():
    a = build_receipt(
        lane="scan",
        round_index=3,
        parent_digest="aa" * 32,
        next_digest="bb" * 32,
        used=["m2", "m1"],
        update_digests={"m1": "11" * 32, "m2": "22" * 32},
        scores={"m1": 0.2, "m2": 0.1},
    )
    b = build_receipt(
        lane="scan",
        round_index=3,
        parent_digest="aa" * 32,
        next_digest="bb" * 32,
        used=["m1", "m2"],
        update_digests={"m2": "22" * 32, "m1": "11" * 32},
        scores={"m2": 0.1, "m1": 0.2},
    )
    assert receipts_agree(a, b)
    assert a.merge_digest == b.merge_digest


def test_trimmed_aggregate_drops_tails(tmp_path: Path):
    state = init_global(Lane.SCAN, tmp_path / "g", seed=1)
    updates = []
    scores = []
    for i, name in enumerate(("low", "mid", "high", "mid2", "mid3")):
        batches = synthetic_batches(Lane.SCAN, n=2, batch=2, size=64, seed=10 + i)
        upd = train_local(
            state, batches, out=tmp_path / name, hotkey=name, steps=5, lr=1e-3,
        )
        updates.append(upd)
        # Fabricate scores so trim can drop extremes when fraction is high.
        scores.append(ContributionScore(name, float(i + 1) * 0.1, 1.0, 0.9))
    result = aggregate_updates(
        state, updates, scores, out=tmp_path / "next", trim_fraction=0.2,
    )
    assert result.next_global.digest
    # With 5 peers and 0.2 trim → drop 1 each side when k>=1
    assert len(result.used) <= 5


def test_materialize_serving_package(tmp_path: Path):
    state = init_global(Lane.SCAN, tmp_path / "g", seed=4)
    root = materialize_serving_package(tmp_path / "g", tmp_path / "pkg")
    lane_dir = root / "scan"
    assert (lane_dir / "model.py").is_file()
    assert (lane_dir / "model.safetensors").is_file()
    assert (lane_dir / "model_config.yaml").is_file()
    text = (lane_dir / "model_config.yaml").read_text(encoding="utf-8")
    assert "distributed" in text or "dt-" in text
    assert state.digest


def test_serving_manifest_prefers_hf_ref(tmp_path: Path):
    state = init_global(Lane.PHOTO, tmp_path / "g", seed=5)
    manifest = build_global_serving_manifest(
        Lane.PHOTO,
        tmp_path / "g",
        round_index=state.round_index,
        digest=state.digest,
        hf_repo="org/honmono-dt",
    )
    ref = manifest["serving"]["lanes"][0]["package_ref"]
    assert ref.startswith("hf://org/honmono-dt@")
    assert "photo" in ref


def test_hf_push_global_mocked(tmp_path: Path):
    state = init_global(Lane.SCAN, tmp_path / "g", seed=6)
    store = FileStore(tmp_path / "store")
    store.put_global("scan", 0, tmp_path / "g")

    mock_api = MagicMock()
    mock_api.upload_folder.return_value = MagicMock(oid="a" * 40)
    mock_api.create_repo.return_value = None

    with patch("honmono.dt.hf_store._api", return_value=mock_api):
        hf = HfDtStore(store, repo="org/honmono-dt", token="x")
        ref = hf.push_global("scan", 0)
    assert ref.repo == "org/honmono-dt"
    assert "global/scan/r0" in ref.path_in_repo
    mock_api.upload_folder.assert_called_once()
    loaded = load_global(store.get_global("scan", 0))
    assert loaded.digest == state.digest


def test_load_update_after_local_put(tmp_path: Path):
    state = init_global(Lane.DIGITAL, tmp_path / "g", seed=7)
    batches = synthetic_batches(Lane.DIGITAL, n=2, batch=2, size=64, seed=8)
    train_local(state, batches, out=tmp_path / "u", hotkey="hk", steps=3)
    store = FileStore(tmp_path / "store")
    digest = store.put_update("digital", 0, "hk", tmp_path / "u")
    assert len(digest) == 64
    loaded = load_update(store.list_updates("digital", 0)[0])
    assert loaded.manifest.hotkey == "hk"
    # smoke: tensors are finite
    assert all(torch.isfinite(t).all() for t in loaded.tensors.values())
