from __future__ import annotations

import json
from pathlib import Path

import pytest

from honmono.dt.constants import DIGEST_FILE, GLOBAL_WEIGHTS
from honmono.dt.store import FileStore
from honmono.dt.windows import (
    WindowConfig,
    in_put_phase,
    in_reveal_phase,
    in_update_phase,
    put_deadline,
    reveal_deadline,
    sync_phase,
    window_index,
    window_start,
)


def _weights_dir(tmp: Path, name: str, payload: bytes) -> Path:
    root = tmp / name
    root.mkdir(parents=True)
    (root / GLOBAL_WEIGHTS).write_bytes(payload)
    (root / "meta.txt").write_text("ok", encoding="utf-8")
    return root


def test_window_phases_and_deadlines():
    cfg = WindowConfig(window_blocks=100, put_blocks=40, update_blocks=0, reveal_blocks=0)
    assert window_index(0, cfg) == 0
    assert window_index(99, cfg) == 0
    assert window_index(100, cfg) == 1
    assert window_start(2, cfg) == 200
    assert put_deadline(2, cfg) == 240

    assert in_put_phase(0, cfg) and in_put_phase(39, cfg)
    assert not in_put_phase(40, cfg)
    assert sync_phase(40, cfg) and sync_phase(99, cfg)
    assert not sync_phase(39, cfg)
    assert not sync_phase(100, cfg)
    assert in_put_phase(100, cfg)


def test_iota_window_defaults_from_constants():
    cfg = WindowConfig()
    assert cfg.window_blocks == 360
    assert cfg.update_blocks == 60
    assert cfg.put_blocks == 180
    assert cfg.reveal_blocks == 60
    assert in_update_phase(0, cfg) and in_update_phase(59, cfg)
    assert in_put_phase(60, cfg) and in_put_phase(239, cfg)
    assert in_reveal_phase(240, cfg) and in_reveal_phase(299, cfg)
    assert sync_phase(300, cfg) and sync_phase(359, cfg)
    assert put_deadline(0, cfg) == 240
    assert reveal_deadline(0, cfg) == 300
    assert not in_put_phase(0, cfg)
    assert not sync_phase(299, cfg)


def test_file_store_global_update_aggregate(tmp_path: Path):
    store = FileStore(tmp_path / "store")
    g0 = _weights_dir(tmp_path, "g0", b"theta-0")
    g1 = _weights_dir(tmp_path, "g1", b"theta-1")

    d0 = store.put_global("scan", 0, g0)
    d1 = store.put_global("scan", 1, g1)
    assert d0 != d1
    assert (store.get_global("scan", 0) / DIGEST_FILE).read_text().strip() == d0
    assert store.get_global("scan").name == "r1"
    assert (store.get_global("scan") / GLOBAL_WEIGHTS).read_bytes() == b"theta-1"

    u_a = _weights_dir(tmp_path, "ua", b"delta-a")
    u_b = _weights_dir(tmp_path, "ub", b"delta-b")

    da = store.put_update("scan", 1, "hk-a", u_a)
    db = store.put_update("scan", 1, "hk-b", u_b)
    assert da != db
    updates = store.list_updates("scan", 1)
    assert [p.name for p in updates] == ["hk-a", "hk-b"]
    assert store.list_updates("scan", 9) == []

    report = {"used": ["hk-a"], "next_digest": "abc"}
    path = store.put_aggregate("scan", 1, report)
    assert path.name == "aggregate.json"
    assert json.loads(path.read_text(encoding="utf-8")) == report


def test_get_global_missing_raises(tmp_path: Path):
    store = FileStore(tmp_path / "empty")
    with pytest.raises(FileNotFoundError):
        store.get_global("photo")
    with pytest.raises(FileNotFoundError):
        store.get_global("photo", 3)
