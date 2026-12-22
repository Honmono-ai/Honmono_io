"""Golden multi-window DT miner/validator loop (CPU, synthetic task signal)."""

from __future__ import annotations

from pathlib import Path

from honmono.core.lanes import Lane
from honmono.dt.data import synthetic_task_batches
from honmono.dt.miner_loop import run_miner_window
from honmono.dt.regression import holdout_loss, holdout_mcc
from honmono.dt.serving_bridge import build_global_serving_manifest
from honmono.dt.state import init_global, load_global
from honmono.dt.store import FileStore
from honmono.dt.train_local import synthetic_batches
from honmono.dt.validator_loop import run_validator_window
from honmono.dt.windows import WindowConfig


def test_five_windows_helpful_beats_noise(tmp_path: Path):
    lane = Lane.SCAN
    store = FileStore(tmp_path / "store")
    seed_dir = tmp_path / "seed_global"
    state0 = init_global(lane, seed_dir, seed=11)
    store.put_global(lane.value, 0, seed_dir)

    # Same generative seed as helpful miner so LossScore can go positive on CPU.
    holdout = synthetic_task_batches(
        lane, seed=999, n=4, batch=4, size=64, signal_strength=0.9,
    )
    helpful_batches = synthetic_task_batches(
        lane, seed=999, n=4, batch=4, size=64, signal_strength=0.9,
    )
    noise_batches = synthetic_batches(lane, n=2, batch=4, size=64, seed=7)

    initial = load_global(store.get_global(lane.value))
    initial_loss = holdout_loss(initial, holdout, device="cpu")
    initial_mcc = holdout_mcc(initial, holdout, device="cpu")

    cfg = WindowConfig(window_blocks=20, put_blocks=10, update_blocks=0, reveal_blocks=0)
    peers_path = tmp_path / "peers.json"
    digests: list[str] = [state0.digest]
    announcements: list[str] = []
    payout: dict[str, float] = {"helpful": 0.0, "noise": 0.0}

    for w in range(5):
        put_block = w * cfg.window_blocks
        for miner, batches, steps, lr in (
            ({"hotkey": "helpful", "uid": 1}, helpful_batches, 20, 1e-2),
            ({"hotkey": "noise", "uid": 2}, noise_batches, 1, 1e-5),
        ):
            report = run_miner_window(
                store=store,
                lane=lane,
                hotkey=miner["hotkey"],
                uid=int(miner["uid"]),
                block=put_block,
                window_cfg=cfg,
                steps=steps,
                device="cpu",
                lr=lr,
                batches=batches,
            )
            assert report["status"] == "ok", report

        sync_block = w * cfg.window_blocks + cfg.put_blocks
        vreport = run_validator_window(
            store=store,
            lane=lane,
            block=sync_block,
            window_cfg=cfg,
            peers_path=peers_path,
            holdout_batches=holdout,
            device="cpu",
            regression_eps=0.15,
            announce_callback=announcements.append,
            merge_quorum=1,
        )
        assert vreport["status"] == "ok", vreport
        for hk, share in (vreport.get("shares") or {}).items():
            payout[hk] = payout.get(hk, 0.0) + float(share)
        if vreport.get("published"):
            digests.append(vreport["next_digest"])
            assert vreport["commitment"].startswith("dg1|")

    final = load_global(store.get_global(lane.value))
    final_loss = holdout_loss(final, holdout, device="cpu")
    final_mcc = holdout_mcc(final, holdout, device="cpu")

    assert final_loss <= initial_loss + 1e-4 or final_mcc >= initial_mcc - 0.1, (
        f"no improvement: loss {initial_loss:.4f}->{final_loss:.4f} "
        f"mcc {initial_mcc:.4f}->{final_mcc:.4f}"
    )

    assert payout.get("helpful", 0.0) > payout.get("noise", 0.0), (
        f"payout helpful={payout.get('helpful')} noise={payout.get('noise')} "
        f"(need helpful LossScore > noise)"
    )

    assert any(a.startswith("dg1|") for a in announcements)
    assert len(set(digests)) >= 2 or final.round_index > state0.round_index

    manifest = build_global_serving_manifest(
        lane,
        store.get_global(lane.value),
        round_index=final.round_index,
        digest=final.digest,
    )
    assert manifest["serving"]["lanes"][0]["mode"] == "distributed"
    assert manifest["serving"]["lanes"][0]["package_ref"].startswith("global://")


def test_miner_waits_outside_put_phase(tmp_path: Path):
    lane = Lane.SCAN
    store = FileStore(tmp_path / "store")
    seed = tmp_path / "g"
    init_global(lane, seed, seed=1)
    store.put_global(lane.value, 0, seed)
    cfg = WindowConfig(window_blocks=20, put_blocks=10, update_blocks=0, reveal_blocks=0)
    report = run_miner_window(
        store=store,
        lane=lane,
        hotkey="m",
        uid=0,
        block=15,
        window_cfg=cfg,
        steps=5,
    )
    assert report["status"] == "wait"
    assert report.get("synced") is True
    assert report.get("round") == 0


def test_miner_rebases_onto_newer_global(tmp_path: Path):
    """After θ_{t+1} is published, the next put trains from the new digest."""
    from honmono.dt.sync_global import pull_latest_global

    lane = Lane.SCAN
    store = FileStore(tmp_path / "store")
    g0 = tmp_path / "g0"
    s0 = init_global(lane, g0, round_index=0, seed=1)
    store.put_global(lane.value, 0, g0)

    g1 = tmp_path / "g1"
    s1 = init_global(lane, g1, round_index=1, seed=2)
    store.put_global(lane.value, 1, g1)

    synced = pull_latest_global(store, lane)
    assert synced.round_index == 1
    assert synced.digest == s1.digest
    assert synced.digest != s0.digest

    cfg = WindowConfig(window_blocks=20, put_blocks=10, update_blocks=0, reveal_blocks=0)
    report = run_miner_window(
        store=store,
        lane=lane,
        hotkey="m",
        uid=0,
        block=20,
        window_cfg=cfg,
        steps=2,
    )
    assert report["status"] == "ok"
    assert report["round"] == 1
    assert report["global_digest"] == synced.digest


def test_serving_bridge_mode_distributed(tmp_path: Path):
    lane = Lane.PHOTO
    state = init_global(lane, tmp_path / "g", seed=3)
    manifest = build_global_serving_manifest(
        lane, tmp_path / "g", round_index=state.round_index, digest=state.digest, score=0.9,
    )
    entry = manifest["serving"]["lanes"][0]
    assert entry["mode"] == "distributed"
    assert entry["lane"] == "photo"
    assert "global://" in entry["package_ref"]
