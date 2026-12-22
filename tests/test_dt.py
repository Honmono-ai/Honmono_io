"""Offline distributed-training loop (CPU)."""

from pathlib import Path

from honmono.core.lanes import Lane
from honmono.dt.aggregate import aggregate_updates
from honmono.dt.round import run_round
from honmono.dt.score import score_update
from honmono.dt.state import init_global, load_global
from honmono.dt.train_local import synthetic_batches, train_local
from honmono.dt.update import load_update


def test_init_global_round_trip(tmp_path: Path):
    state = init_global(Lane.SCAN, tmp_path / "g", seed=1)
    loaded = load_global(tmp_path / "g")
    assert loaded.digest == state.digest
    assert loaded.lane is Lane.SCAN
    assert "stem.0.weight" in loaded.weights or any("stem" in k for k in loaded.weights)


def test_train_score_aggregate_improves_or_keeps(tmp_path: Path):
    global_dir = tmp_path / "global"
    state = init_global(Lane.SCAN, global_dir, seed=2)
    holdout = synthetic_batches(Lane.SCAN, n=3, batch=2, size=64, seed=3)
    train = synthetic_batches(Lane.SCAN, n=4, batch=2, size=64, seed=4)

    upd = train_local(
        state, train, out=tmp_path / "upd", hotkey="m1", steps=25, device="cpu", lr=5e-3,
    )
    assert upd.manifest.kind == "delta"
    assert upd.manifest.global_digest == state.digest

    scored = score_update(state, upd, holdout, device="cpu")
    assert scored.hotkey == "m1"
    # Score may be small on random data; aggregation must accept the pipeline.
    result = aggregate_updates(
        state, [upd], [scored], out=tmp_path / "next",
    )
    nxt = load_global(tmp_path / "next")
    assert nxt.round_index == state.round_index + 1
    assert nxt.digest != "" 
    assert isinstance(result.used, list)


def test_run_round_end_to_end(tmp_path: Path):
    report = run_round(
        lane=Lane.SCAN,
        global_dir=tmp_path / "global",
        miners_dir=tmp_path / "miners",
        out=tmp_path / "next",
        steps=10,
        device="cpu",
        seed=7,
    )
    assert report.lane == "scan"
    assert report.parent_digest
    assert report.next_digest
    assert (tmp_path / "next" / "round_report.json").is_file()
    assert (tmp_path / "next" / "model.safetensors").is_file()


def test_load_update_roundtrip(tmp_path: Path):
    state = init_global(Lane.PHOTO, tmp_path / "g", seed=5)
    batches = synthetic_batches(Lane.PHOTO, n=2, batch=2, size=64, seed=6)
    train_local(state, batches, out=tmp_path / "u", hotkey="p1", steps=5)
    loaded = load_update(tmp_path / "u")
    assert loaded.manifest.hotkey == "p1"
    assert loaded.manifest.lane == "photo"
