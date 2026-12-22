"""Review-v3 regression: commitments, window-once, registration, masks, dg1."""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

from honmono.chain.commitments import DtUpdateCommitment, OnChainCommitment
from honmono.core.lanes import Lane
from honmono.dt.admission import filter_registered
from honmono.dt.consensus import build_receipt, decide_publish
from honmono.dt.data import batches_from_items, synthetic_task_batches
from honmono.dt.miner_loop import reveal_miner_update, run_miner_window
from honmono.dt.state import init_global
from honmono.dt.store import FileStore
from honmono.dt.sync_global import _digest_matches
from honmono.dt.update import load_update
from honmono.dt.validator_loop import run_validator_window
from honmono.dt.windows import WindowConfig
from honmono.starter.common import TrainItem


def test_filter_registered_empty_map_blocks_everyone():
    kept, blocked = filter_registered(["a", "b"], {})
    assert kept == []
    assert blocked == ["a", "b"]
    kept_off, blocked_off = filter_registered(["a"], None)
    assert kept_off == ["a"] and blocked_off == []


def test_digest_matches_short_and_full():
    full = "ab" * 32
    assert _digest_matches(full, full[:32])
    assert not _digest_matches(full, "cd" * 16)


def test_decide_publish_majority_survives_one_dissent():
    local = build_receipt(
        lane="scan", round_index=1, parent_digest="aa" * 32, next_digest="bb" * 32,
        used=["m1"], update_digests={"m1": "11" * 32}, scores={"m1": 0.5},
    )
    peer_ok = build_receipt(
        lane="scan", round_index=1, parent_digest="aa" * 32, next_digest="bb" * 32,
        used=["m1"], update_digests={"m1": "11" * 32}, scores={"m1": 0.5},
    )
    peer_bad = build_receipt(
        lane="scan", round_index=1, parent_digest="aa" * 32, next_digest="cc" * 32,
        used=["m1"], update_digests={"m1": "11" * 32}, scores={"m1": 0.5},
    )
    assert decide_publish(local, [peer_ok, peer_bad], quorum=2) == "publish"


def test_load_update_rejects_non_finite(tmp_path: Path):
    from safetensors.torch import save_file

    root = tmp_path / "u"
    root.mkdir()
    save_file({"w": torch.tensor([float("nan")])}, str(root / "model.safetensors"))
    (root / "manifest.json").write_text(
        '{"hotkey":"m","lane":"scan","round":0,"global_digest":"","kind":"delta"}',
        encoding="utf-8",
    )
    try:
        load_update(root)
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_window_runs_once(tmp_path: Path):
    lane = Lane.SCAN
    store = FileStore(tmp_path / "store")
    seed = tmp_path / "g"
    init_global(lane, seed, seed=3)
    store.put_global(lane.value, 0, seed)
    holdout = synthetic_task_batches(lane, seed=1, n=2, batch=2, size=32)
    cfg = WindowConfig(window_blocks=20, put_blocks=10, update_blocks=0, reveal_blocks=0)
    run_miner_window(
        store=store, lane=lane, hotkey="m", uid=1, block=0, window_cfg=cfg,
        steps=2, batches=holdout,
    )
    first = run_validator_window(
        store=store, lane=lane, block=10, window_cfg=cfg,
        peers_path=tmp_path / "peers.json", holdout_batches=holdout,
        merge_quorum=1,
    )
    second = run_validator_window(
        store=store, lane=lane, block=12, window_cfg=cfg,
        peers_path=tmp_path / "peers.json", holdout_batches=holdout,
        merge_quorum=1,
    )
    assert first["status"] in {"ok", "diverge"}
    assert second["status"] == "wait"
    assert second.get("reason") == "window_already_handled"


def test_live_commitments_ignore_uncommitted_updates(tmp_path: Path):
    lane = Lane.SCAN
    store = FileStore(tmp_path / "store")
    seed = tmp_path / "g"
    init_global(lane, seed, seed=4)
    store.put_global(lane.value, 0, seed)
    holdout = synthetic_task_batches(lane, seed=2, n=2, batch=2, size=32)
    cfg = WindowConfig(window_blocks=20, put_blocks=10, update_blocks=0, reveal_blocks=0)
    run_miner_window(
        store=store, lane=lane, hotkey="honest", uid=1, block=0, window_cfg=cfg,
        steps=2, batches=holdout,
    )
    run_miner_window(
        store=store, lane=lane, hotkey="sneak", uid=2, block=0, window_cfg=cfg,
        steps=2, batches=holdout,
    )
    from honmono.dt.update import compute_update_digest

    digest = compute_update_digest(store._update_dir(lane.value, 0, "honest"))
    commit = DtUpdateCommitment.for_update(lane.value, 0, digest, window=0).encode()
    report = run_validator_window(
        store=store, lane=lane, block=10, window_cfg=cfg,
        peers_path=tmp_path / "peers.json", holdout_batches=holdout,
        merge_quorum=1,
        commitments=[OnChainCommitment("honest", 5, commit)],
        put_deadline_block=10,
        uid_by_hotkey={"honest": 1, "sneak": 2},
    )
    assert "sneak" not in (report.get("scores") or {})
    assert "honest" in (report.get("scores") or {})


def test_live_miner_commits_before_upload(tmp_path: Path, monkeypatch):
    lane = Lane.SCAN
    store = FileStore(tmp_path / "store")
    seed = tmp_path / "g"
    init_global(lane, seed, seed=5)
    store.put_global(lane.value, 0, seed)
    holdout = synthetic_task_batches(lane, seed=3, n=2, batch=2, size=32)
    cfg = WindowConfig(window_blocks=20, put_blocks=10, update_blocks=0, reveal_blocks=0)
    pushed: list[str] = []
    committed: list[str] = []

    def fake_push(*_a, **_k):
        pushed.append("pushed")
        return "hf://miner/repo"

    monkeypatch.setattr("honmono.dt.miner_loop._push_miner_update", fake_push)
    report = run_miner_window(
        store=store, lane=lane, hotkey="m", uid=1, block=0, window_cfg=cfg,
        steps=1, batches=holdout, commit_callback=committed.append,
    )
    assert report["status"] == "ok"
    assert committed and committed[0].startswith(("dt1|", "dt2|"))
    assert pushed == []

    revealed = reveal_miner_update(
        store=store, lane=lane, hotkey="m", round_index=int(report["round"]),
    )
    assert revealed["status"] == "revealed"
    assert revealed["digest"] == report["digest"]
    assert pushed == ["pushed"]


def test_late_put_commit_does_not_replace_committed_update(tmp_path: Path):
    lane = Lane.SCAN
    store = FileStore(tmp_path / "store")
    seed = tmp_path / "g"
    init_global(lane, seed, seed=9)
    store.put_global(lane.value, 0, seed)
    holdout = synthetic_task_batches(lane, seed=4, n=2, batch=2, size=32)
    cfg = WindowConfig(window_blocks=20, put_blocks=10, update_blocks=0, reveal_blocks=0)
    first = run_miner_window(
        store=store, lane=lane, hotkey="m", uid=1, block=0, window_cfg=cfg,
        steps=1, batches=holdout, commit_callback=lambda _payload: None,
        continue_training=True,
    )
    committed = first["digest"]
    path = store._update_dir(lane.value, 0, "m")
    assert (path / "digest").read_text(encoding="utf-8").strip() == committed

    def late_commit(_payload: str) -> None:
        raise RuntimeError("put phase closed")

    try:
        run_miner_window(
            store=store, lane=lane, hotkey="m", uid=1, block=0, window_cfg=cfg,
            steps=1, batches=holdout, commit_callback=late_commit,
            continue_training=True,
        )
        raise AssertionError("late commit should fail")
    except RuntimeError as exc:
        assert "put phase closed" in str(exc)
    assert (path / "digest").read_text(encoding="utf-8").strip() == committed
    mismatched = reveal_miner_update(
        store=store, lane=lane, hotkey="m", round_index=0,
        expected_digest="0" * 64,
    )
    assert mismatched["status"] == "error"
    assert mismatched["reason"] == "digest_mismatch"


class _TickChain:
    offline = True

    def __init__(self, block: int) -> None:
        self._block = int(block)

    def block(self) -> int:
        return self._block


def test_miner_tick_commits_once_per_put_window(tmp_path: Path):
    from honmono.dt.live import miner_tick

    lane = Lane.SCAN
    store = FileStore(tmp_path / "store")
    seed = tmp_path / "g"
    init_global(lane, seed, seed=6)
    store.put_global(lane.value, 0, seed)
    cfg = WindowConfig(window_blocks=20, put_blocks=10, update_blocks=0, reveal_blocks=0)
    chain = _TickChain(0)
    first = miner_tick(
        chain=chain, store=store, lane=lane, hotkey="m", uid=1,
        window_cfg=cfg, steps=1, write_chain=False,
    )
    second = miner_tick(
        chain=chain, store=store, lane=lane, hotkey="m", uid=1,
        window_cfg=cfg, steps=1, write_chain=False,
    )
    assert first["status"] == "ok"
    assert first["commitment"].startswith(("dt1|", "dt2|"))
    assert second["status"] == "training"
    assert second["continued"] is True
    assert int(second["steps"]) > int(first["steps"])

    chain._block = 10
    revealed = miner_tick(
        chain=chain, store=store, lane=lane, hotkey="m", uid=1,
        window_cfg=cfg, steps=1, write_chain=False,
    )
    again = miner_tick(
        chain=chain, store=store, lane=lane, hotkey="m", uid=1,
        window_cfg=cfg, steps=1, write_chain=False,
    )
    assert revealed["status"] in {"revealed", "committed"}
    assert again["status"] == "already_revealed"


def test_miner_tick_updates_then_trains_then_submits(tmp_path: Path):
    from honmono.dt.live import miner_tick

    lane = Lane.SCAN
    store = FileStore(tmp_path / "store")
    seed = tmp_path / "g"
    init_global(lane, seed, seed=8)
    store.put_global(lane.value, 0, seed)
    cfg = WindowConfig()
    chain = _TickChain(0)
    updating = miner_tick(
        chain=chain, store=store, lane=lane, hotkey="m", uid=1,
        window_cfg=cfg, steps=1, write_chain=False,
    )
    assert updating["status"] in {"updated", "syncing"}
    assert store.miner_mark("put", lane.value, "m", 0) is None

    chain._block = 60
    trained = miner_tick(
        chain=chain, store=store, lane=lane, hotkey="m", uid=1,
        window_cfg=cfg, steps=1, write_chain=False,
    )
    assert trained["status"] == "ok"

    chain._block = 240
    revealed = miner_tick(
        chain=chain, store=store, lane=lane, hotkey="m", uid=1,
        window_cfg=cfg, steps=1, write_chain=False,
    )
    assert revealed["status"] in {"revealed", "committed"}

    holdout = synthetic_task_batches(lane, seed=8, n=2, batch=2, size=32)
    scored = run_validator_window(
        store=store, lane=lane, block=300, window_cfg=cfg,
        peers_path=tmp_path / "peers.json", holdout_batches=holdout,
        merge_quorum=1,
    )
    assert scored["status"] in {"ok", "diverge"}


def test_live_miner_refuses_invented_global_when_hf_configured(tmp_path: Path, monkeypatch):
    from honmono.dt.live import miner_tick

    monkeypatch.setenv("HONMONO_DT_HF_REPO", "honmonolabo/monodetector")
    store = FileStore(tmp_path / "store")
    report = miner_tick(
        chain=_TickChain(0), store=store, lane=Lane.SCAN, hotkey="m", uid=1,
        window_cfg=WindowConfig(window_blocks=20, put_blocks=10, update_blocks=0, reveal_blocks=0),
        steps=1, write_chain=False,
    )
    assert report["status"] == "error"
    assert report["reason"] == "missing_global"


def test_pin_determinism_sets_single_thread():
    import torch

    from honmono.dt.determinism import pin_determinism

    pin_determinism(threads=1)
    assert torch.get_num_threads() == 1
    pin_determinism()
    assert torch.get_num_threads() >= 1


def test_batches_from_items_include_masks(tmp_path: Path):
    page = tmp_path / "page.png"
    mask = tmp_path / "page.mask.png"
    Image.new("RGB", (32, 32), (80, 80, 80)).save(page)
    Image.new("L", (32, 32), 255).save(mask)
    batches = batches_from_items(
        [TrainItem(page, 1, mask)], batch_size=1, size=32, seed=0, include_masks=True,
    )
    assert len(batches[0]) == 4
    assert float(batches[0][3][0]) == 1.0
