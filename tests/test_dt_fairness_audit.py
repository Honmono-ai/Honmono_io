"""Comprehensive regression tests for the Honmono_io fairness & safety audit (F1–F18)."""

from __future__ import annotations

import math
import subprocess
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
from PIL import Image

from honmono.core.lanes import Lane
from honmono.dt.admission import filter_duplicate_updates, tensors_digest
from honmono.dt.allowlist import Allowlist, fetch_allowlist_from_api, load_allowlist, save_allowlist
from honmono.dt.consensus import build_receipt, decide_publish, reconcile_inputs
from honmono.dt.data import synthetic_task_batches
from honmono.dt.gauntlet import PeerState, gauntlet_payout, poc_ratio, poc_weight
from honmono.dt.holdout import load_sealed_holdout_items
from honmono.dt.live import flush_miner_multi_commit, miner_tick, should_commit_now
from honmono.dt.miner_loop import run_miner_window
from honmono.dt.publisher import execute_quorum_publish
from honmono.dt.score import score_update_rich
from honmono.dt.state import init_global
from honmono.dt.store import FileStore
from honmono.dt.sync_global import preferred_global_from_chain
from honmono.dt.update import save_delta_update
from honmono.dt.validator_loop import _apply_final_peers, run_validator_window
from honmono.dt.windows import WindowConfig


def _make_delta(parent, seed: int, scale: float = 0.01):
    g = torch.Generator().manual_seed(seed)
    return {
        k: (torch.randn(v.shape, generator=g) * scale).float()
        for k, v in parent.weights.items()
    }


def _write_delta(dest: Path, parent, hotkey: str, delta: dict[str, torch.Tensor]):
    local = {k: (parent.weights[k].float() + delta[k].float()).cpu() for k in parent.weights}
    return save_delta_update(dest, global_state=parent, local=local, hotkey=hotkey)


def test_f1_blocked_miner_and_outlier_cannot_pass_reconcile() -> None:
    """5 validators (30, 28, 25, 15, 2%): minority validator cannot force an unapproved miner in."""
    stakes = {"v1": 30.0, "v2": 28.0, "v3": 25.0, "v4": 15.0, "v5": 2.0}
    dig_good = "11" * 32
    dig_bad = "22" * 32

    def _mk(prop: str, scores: dict[str, float], avail: dict[str, str]):
        r = build_receipt(
            lane="scan",
            round_index=1,
            parent_digest="aa" * 32,
            next_digest="bb" * 32,
            used=sorted(scores),
            update_digests={k: avail[k] for k in scores},
            scores=scores,
            window=1,
            available_updates=avail,
            raw_scores=scores,
        )
        return replace(r, proposer=prop)

    # Even if all 5 saw both updates in available_updates, only 2%-stake v5 scored "unapproved"
    # (and even tries an impossible score 9.99 or plausible 0.5).
    for rogue_score in (9.99, 0.5):
        v1 = _mk("v1", {"good": 0.05}, {"good": dig_good, "unapproved": dig_bad})
        v2 = _mk("v2", {"good": 0.06}, {"good": dig_good, "unapproved": dig_bad})
        v3 = _mk("v3", {"good": 0.05}, {"good": dig_good, "unapproved": dig_bad})
        v4 = _mk("v4", {"good": 0.04}, {"good": dig_good, "unapproved": dig_bad})
        v5 = _mk("v5", {"good": 0.05, "unapproved": rogue_score}, {"good": dig_good, "unapproved": dig_bad})

        res = reconcile_inputs(v1, [v2, v3, v4, v5], quorum=2, stake_by_hotkey=stakes)
        assert res is not None
        agreed_digests, agreed_scores = res
        assert "good" in agreed_scores
        assert "unapproved" not in agreed_scores
        assert "unapproved" not in agreed_digests


def test_f2_miner_safety_margin_and_exact_committed_reveal(tmp_path: Path, monkeypatch) -> None:
    """Miner stops committing 4 blocks before deadline and uploads exact committed snapshot."""
    assert should_commit_now(now_block=235, deadline_block=240, last_commit_block=100) is True
    assert should_commit_now(now_block=236, deadline_block=240, last_commit_block=100) is False
    assert should_commit_now(now_block=239, deadline_block=240, last_commit_block=None) is False

    lane = Lane.SCAN
    store = FileStore(tmp_path / "store")
    seed_dir = tmp_path / "g0"
    init_global(lane, seed_dir, seed=1)
    store.put_global(lane.value, 0, seed_dir)

    cfg = WindowConfig(window_blocks=360, update_blocks=60, put_blocks=180, reveal_blocks=60)
    commits: list[str] = []

    class _FakeChain:
        offline = True

        def __init__(self, blk: int) -> None:
            self._blk = blk

        def block(self) -> int:
            return self._blk

        def commit(self, payload: str) -> None:
            commits.append(payload)

    chain = _FakeChain(80)
    # First tick at block 80: trains and commits digest A.
    r1 = miner_tick(
        chain=chain, store=store, lane=lane, hotkey="minerA", uid=1,
        window_cfg=cfg, steps=1, write_chain=True,
    )
    assert r1["status"] == "ok"
    assert len(commits) == 1
    committed_digest = r1["digest"]

    # Second tick at block 238 (2 blocks before deadline=240, inside 4-block safety margin):
    # Trains further (new local digest B != A), MUST NOT overwrite chain commit!
    chain._blk = 238
    r2 = miner_tick(
        chain=chain, store=store, lane=lane, hotkey="minerA", uid=1,
        window_cfg=cfg, steps=2, write_chain=True,
    )
    assert r2["digest"] != committed_digest
    assert len(commits) == 1  # No risky late commit!

    # Now enter reveal phase at block 250: MUST reveal exact committed digest A, not digest B!
    revealed_dirs: list[Path] = []

    def _fake_push(_store, _lane, _round, _hk, *, src_dir=None):
        assert src_dir is not None
        revealed_dirs.append(Path(src_dir))
        return "hf://miner/repo"

    monkeypatch.setattr("honmono.dt.miner_loop._push_miner_update", _fake_push)
    chain._blk = 250
    rev = miner_tick(
        chain=chain, store=store, lane=lane, hotkey="minerA", uid=1,
        window_cfg=cfg, steps=1, write_chain=True,
    )
    assert rev["status"] == "revealed"
    assert rev["digest"] == committed_digest
    assert revealed_dirs and "committed" in str(revealed_dirs[0])

    # Explicit flush_miner_multi_commit inside safety margin also returns None even with force=True.
    chain._blk = 238
    assert flush_miner_multi_commit(
        chain=chain, store=store, hotkey="minerA", window=0, cfg=cfg, force=True,
    ) is None


def test_f3_stalled_round_sketches_and_publisher_resilience(tmp_path: Path) -> None:
    """Stalled round never flags a miner against its own prior update; publisher survives 1 missing file."""
    lane = Lane.SCAN
    store = FileStore(tmp_path / "store")
    seed_dir = tmp_path / "g0"
    g0 = init_global(lane, seed_dir, seed=2)
    store.put_global(lane.value, 0, seed_dir)

    d_a1 = _make_delta(g0, seed=10, scale=0.02)
    u_a1 = _write_delta(tmp_path / "ua1", g0, "minerA", d_a1)
    # minerA continues training slightly on same stalled round -> very high cosine to u_a1
    d_a2 = {k: v + 0.0005 * torch.ones_like(v) for k, v in d_a1.items()}
    u_a2 = _write_delta(tmp_path / "ua2", g0, "minerA", d_a2)
    # minerB copies minerA's earlier window-0 update
    u_b = _write_delta(tmp_path / "ub", g0, "minerB", d_a1)

    _, _, meta0 = filter_duplicate_updates([u_a1], score_by_hotkey={"minerA": 0.5}, hotkeys=["minerA"])
    store.put_round_sketches(
        lane.value,
        0,
        window=0,
        digests=meta0["digests"],
        projections={hk: v.detach().cpu().float().tolist() for hk, v in meta0["projections"].items()},
    )
    prior_raw = store.get_prior_round_sketches_by_hotkey(lane.value, 0, before_window=1)
    prior_entries = [(hk, dig, torch.tensor(p, dtype=torch.float32)) for hk, dig, p in prior_raw]

    kept, blocked, _ = filter_duplicate_updates(
        [u_a2, u_b],
        score_by_hotkey={"minerA": 0.6, "minerB": 0.55},
        hotkeys=["minerA", "minerB"],
        prior_entries=prior_entries,
    )
    assert [u.manifest.hotkey for u in kept] == ["minerA"]
    assert blocked == ["minerB"]

    # Publisher resilience: minerA exists, weak griefer minerB deleted its file -> still publishes minerA!
    store.put_update(lane.value, 0, "minerA", tmp_path / "ua1")
    r1 = build_receipt(
        lane=lane.value,
        round_index=0,
        parent_digest=g0.digest,
        next_digest="cc" * 32,
        used=["minerA", "minerB"],
        update_digests={"minerA": tensors_digest(u_a1.tensors), "minerB": "99" * 32},
        scores={"minerA": 0.05, "minerB": 0.001},
        window=0,
    )
    r1 = replace(r1, proposer="val1")
    r2 = replace(r1, proposer="val2")
    pub = execute_quorum_publish(
        lane=lane.value,
        round_index=0,
        receipts=[r1, r2],
        store_root=tmp_path / "store",
        hf_repo="",
        hf_token="",
        quorum=2,
        require_signed=False,
        run_smoke=False,
    )
    assert pub["next_round"] == 1
    assert pub["used"] == ["minerA"]
    assert pub["dropped_missing"] == ["minerB"]


def test_f5_day_one_equal_pay_and_equal_ties() -> None:
    """Newcomer gets full merit pay on Day 1; tied miners split equally regardless of hotkey spelling."""
    # 9 veterans with 50 rounds of history + 1 brand-new miner all scoring 0.02
    peers = {f"vet{i}": PeerState(hotkey=f"vet{i}", mu=40.0, sigma=2.0, binary_ma=1.0) for i in range(9)}
    scores = {f"vet{i}": 0.02 for i in range(9)}
    scores["newcomer"] = 0.02
    payout = gauntlet_payout(peers, scores, top_k=10, update_ratings=True)
    assert abs(payout["newcomer"] - 0.10) < 1e-6

    # 10 brand-new miners with identical score -> exact 10% each (no alphabetical hotkey bias)
    tied_peers: dict[str, PeerState] = {}
    tied_scores = {f"hk_{chr(65 + i)}": 0.02 for i in range(10)}
    tied_pay = gauntlet_payout(tied_peers, tied_scores, top_k=10, update_ratings=True)
    for hk, sh in tied_pay.items():
        assert abs(sh - 0.10) < 1e-6, f"hotkey bias for {hk}: {sh}"

    # Two miners with 0.0201 vs 0.0200 -> proportional (~50.25% vs ~49.75%), not 99.9% vs 0.1%
    close_pay = gauntlet_payout({}, {"a": 0.0201, "b": 0.0200}, top_k=10, update_ratings=True)
    assert 0.50 < close_pay["a"] < 0.51
    assert 0.49 < close_pay["b"] < 0.50


def test_f7_ontime_outside_top10_not_punished_and_linear_absence_decay(tmp_path: Path) -> None:
    """Miners ranked 11+ on time stay active; genuinely absent miners decay once per missed window."""
    peers_file = tmp_path / "peers.json"
    all_12 = {f"m{i:02d}": 0.10 - i * 0.005 for i in range(12)}
    top_10 = {f"m{i:02d}": all_12[f"m{i:02d}"] for i in range(10)}

    # Seed absent peer as well
    peers_init, _ = _apply_final_peers(
        peers_file,
        active_scores={**top_10, "absent_miner": 0.01},
        sync_scores={},
        poc_scores={},
        malformed_registered=[],
        power=2.0,
        target_round=0,
        delivered_hotkeys=set(all_12) | {"absent_miner"},
    )
    assert peers_init["m11"].binary_ma == 1.0

    # Run 4 windows where m11 delivers on time (outside top 10) and absent_miner stays away.
    for r in range(1, 5):
        peers, _ = _apply_final_peers(
            peers_file,
            active_scores=top_10,
            sync_scores={},
            poc_scores={},
            malformed_registered=[],
            power=2.0,
            target_round=r,
            delivered_hotkeys=set(all_12),
        )
    # m11 was never absent -> binary_ma stays 1.0!
    assert abs(peers["m11"].binary_ma - 1.0) < 1e-9
    # absent_miner missed 4 windows -> exact 0.75^4 (linear exponent, not quadratic 0.75^10!)
    assert abs(peers["absent_miner"].binary_ma - (0.75 ** 4)) < 1e-6


def test_f9_allowlist_missing_mode_never_fails_open(tmp_path: Path, monkeypatch) -> None:
    """An API payload missing `mode` must NOT fail open or overwrite the cached allowlist."""
    cache = tmp_path / "allowlist.json"
    save_allowlist(cache, Allowlist(hotkeys={"hk_approved"}, mode="allow", source="seed"))
    monkeypatch.setenv("HONMONO_API_URL", "https://api.example.test")
    monkeypatch.setenv("HONMONO_VALIDATOR_TOKEN", "hm_val_test")
    monkeypatch.setenv("HONMONO_DT_ALLOWLIST_PATH", str(cache))

    fake_resp = MagicMock()
    fake_resp.status_code = 200
    fake_resp.json.return_value = {"hotkeys": []}  # Missing `mode`!
    monkeypatch.setattr("honmono.dt.report_api._request_with_retry", lambda *_a, **_k: fake_resp)

    fetched = fetch_allowlist_from_api()
    assert fetched is None
    cached = load_allowlist(cache)
    assert cached.mode == "allow"
    assert cached.hotkeys == {"hk_approved"}


def test_f10_sync_global_refuses_api_without_permits(monkeypatch) -> None:
    """On live chains, refuse validator-quorum API globals when metagraph permits are unreadable."""

    class _LiveChainNoSnap:
        offline = False

        def owner_hotkey(self):
            return ""

        def commitments(self):
            return []

        def snapshot(self, refresh: bool = False):
            del refresh
            raise RuntimeError("subtensor timeout")

    fake_globals = {
        "scan": {
            "round": 5,
            "digest": "ab" * 32,
            "pin_attestations": [{"proposer": "fake", "signature": "sig"}],
        }
    }
    monkeypatch.setattr("honmono.dt.report_api.pull_dt_globals", lambda: fake_globals)
    assert preferred_global_from_chain(_LiveChainNoSnap(), Lane.SCAN) is None


def test_f11_allowlist_runs_before_copy_filter(tmp_path: Path, monkeypatch) -> None:
    """An unapproved outsider with a slightly better near-copy cannot evict an approved miner."""
    lane = Lane.SCAN
    store = FileStore(tmp_path / "store")
    seed_dir = tmp_path / "g0"
    g0 = init_global(lane, seed_dir, seed=7)
    store.put_global(lane.value, 0, seed_dir)
    holdout = synthetic_task_batches(lane, seed=11, n=2, batch=4, size=32, signal_strength=0.9)
    cfg = WindowConfig(window_blocks=20, put_blocks=10, update_blocks=0, reveal_blocks=0)

    # Approved miner trains honestly
    run_miner_window(
        store=store, lane=lane, hotkey="approved_hk", uid=1, block=0, window_cfg=cfg,
        steps=5, lr=1e-2, batches=holdout,
    )
    # Unapproved outsider submits an identical copy (or slightly nudged copy)
    app_dir = store._update_dir(lane.value, 0, "approved_hk")
    from honmono.dt.update import load_update

    u_app = load_update(app_dir)
    out_dir = tmp_path / "outsider_upd"
    _write_delta(out_dir, g0, "outsider_hk", {k: v * 1.001 for k, v in u_app.tensors.items()})
    store.put_update(lane.value, 0, "outsider_hk", out_dir)

    monkeypatch.setattr(
        "honmono.dt.allowlist.resolve_allowlist",
        lambda: Allowlist(hotkeys={"approved_hk"}, mode="allow", source="test"),
    )
    rep = run_validator_window(
        store=store, lane=lane, block=10, window_cfg=cfg,
        peers_path=tmp_path / "peers.json", holdout_batches=holdout, merge_quorum=1,
    )
    assert "approved_hk" in (rep.get("scores") or {})
    assert "outsider_hk" not in (rep.get("scores") or {})
    assert "approved_hk" not in (rep.get("blocked") or [])


def test_f12_decide_publish_waits_for_vote_close() -> None:
    """Fast validators wait for slower peers until all report or fixed vote-close block."""
    base = build_receipt(
        lane="scan", round_index=1, parent_digest="aa" * 32, next_digest="bb" * 32,
        used=["m1"], update_digests={"m1": "11" * 32}, scores={"m1": 0.2}, window=1,
    )
    v1 = replace(base, proposer="v1")
    v2 = replace(base, proposer="v2")
    v3 = replace(base, proposer="v3")
    stakes = {"v1": 40.0, "v2": 35.0, "v3": 25.0}

    # Before vote-close with only 2 of 3 validators -> await!
    assert decide_publish(
        v1, [v2], quorum=2, stake_by_hotkey=stakes, total_validators=3,
        deadline_reached=False, wait_for_close=True,
    ) == "await"
    # Once all 3 report -> publish immediately!
    assert decide_publish(
        v1, [v2, v3], quorum=2, stake_by_hotkey=stakes, total_validators=3,
        deadline_reached=False, wait_for_close=True,
    ) == "publish"
    # Or at fixed vote-close block -> publish with the 2 who reported!
    assert decide_publish(
        v1, [v2], quorum=2, stake_by_hotkey=stakes, total_validators=3,
        deadline_reached=True, wait_for_close=True,
    ) == "publish"


def test_f13_holdout_masks_and_score_norm_clipping(tmp_path: Path, monkeypatch) -> None:
    """Guide layout loads companion masks; enlarging delta past clip norm cannot boost score."""
    root = tmp_path / "holdout"
    (root / "scan" / "authentic").mkdir(parents=True)
    (root / "scan" / "forged").mkdir(parents=True)
    (root / "scan" / "masks").mkdir(parents=True)
    Image.new("RGB", (32, 32), (200, 200, 200)).save(root / "scan" / "authentic" / "a1.jpg")
    Image.new("RGB", (32, 32), (30, 30, 30)).save(root / "scan" / "forged" / "f1.jpg")
    Image.new("L", (32, 32), 255).save(root / "scan" / "masks" / "f1.png")

    import honmono.dt.holdout as holdout_mod

    monkeypatch.setenv("HONMONO_DT_HOLDOUT_ROOT", str(root))
    monkeypatch.setenv("HONMONO_DT_HOLDOUT_SECRET", "s1")
    monkeypatch.setattr(holdout_mod, "DT_HOLDOUT_ROOT", str(root))
    monkeypatch.setattr(holdout_mod, "DT_HOLDOUT_SECRET", "s1")
    monkeypatch.setattr(holdout_mod, "DT_HOLDOUT_N", 10)
    items = load_sealed_holdout_items(Lane.SCAN, round_index=0)
    forged_items = [it for it in items if it.label == 1]
    assert len(forged_items) == 1
    assert forged_items[0].mask is not None and forged_items[0].mask.name == "f1.png"

    # Score norm clipping: scaling a delta above DT_CLIP_NORM produces identical score.
    g0 = init_global(Lane.SCAN, tmp_path / "g0", seed=3)
    holdout = synthetic_task_batches(Lane.SCAN, seed=5, n=2, batch=2, size=32, signal_strength=0.9)
    big_delta = _make_delta(g0, seed=42, scale=5.0)
    u1 = _write_delta(tmp_path / "u1", g0, "m1", big_delta)
    u2 = _write_delta(tmp_path / "u2", g0, "m2", {k: v * 2.0 for k, v in big_delta.items()})
    s1 = score_update_rich(g0, u1, holdout)
    s2 = score_update_rich(g0, u2, holdout)
    assert math.isclose(s1.score, s2.score, rel_tol=1e-5, abs_tol=1e-6)


def test_f14_poc_pass_fail_does_not_penalize_generalization() -> None:
    """Generalizing updates (equal gain on assigned & random) get full 1.0 PoC weight."""
    assert poc_ratio(0.2, 0.2) == 1.0
    assert poc_weight(poc_ratio(0.2, 0.2)) == 1.0
    assert poc_ratio(0.2, -0.01) == 0.0
    assert poc_weight(poc_ratio(0.2, -0.01)) == 0.25
    assert poc_ratio(0.0, 0.2) == 0.0


def test_f15_miner_doctor_passes_without_validator_token(tmp_path: Path, monkeypatch) -> None:
    """Miners following the guide (HONMONO_API_URL set, no validator token) pass dt doctor."""
    import honmono.dt.doctor as doctor_mod

    data_root = tmp_path / "corpora"
    for lane in ("scan", "photo", "digital"):
        for cls in ("authentic", "forged"):
            d = data_root / "commercial" / lane / cls
            d.mkdir(parents=True)
            Image.new("RGB", (32, 32), (100, 100, 100)).save(d / "p0.jpg")

    monkeypatch.setenv("HONMONO_NETUID", "140")
    monkeypatch.setenv("HONMONO_API_URL", "https://api.honmono.io")
    monkeypatch.delenv("HONMONO_VALIDATOR_TOKEN", raising=False)
    monkeypatch.delenv("HONMONO_BOOTSTRAP_TOKEN", raising=False)
    monkeypatch.delenv("HONMONO_ADMIN_TOKEN", raising=False)
    monkeypatch.setenv("HONMONO_DT_MINER_HF_REPO", "user/honmono-updates")
    monkeypatch.setenv("HONMONO_DT_MINER_HF_TOKEN", "hf_test_token")
    monkeypatch.setenv("HONMONO_DATA_ROOT", str(data_root))
    monkeypatch.setenv("HONMONO_DT_HF_REPO", "honmonolabo/monodetector")
    monkeypatch.setattr(doctor_mod, "NETUID", 140)
    monkeypatch.setattr(doctor_mod, "DT_HF_REPO", "honmonolabo/monodetector")
    monkeypatch.setattr(doctor_mod, "DT_MERGE_QUORUM", 2)

    rep = doctor_mod.run_dt_doctor(live=False, miner=True)
    checks = {c["name"]: c for c in rep["checks"]}
    assert checks["api_token"]["ok"] is True
    assert checks["api_token"]["hard"] is False
    assert checks["miner_hf_token"]["ok"] is True
    assert "mode=open" not in checks["allowlist"]["detail"]
    assert rep["hard_fail"] is False


def test_f16_params_digest_mismatch_splits_merge_digest() -> None:
    """Altering validator scoring/payout knobs changes params_digest and merge_digest."""
    r_honest = build_receipt(
        lane="scan", round_index=1, parent_digest="aa" * 32, next_digest="bb" * 32,
        used=["m1"], update_digests={"m1": "11" * 32}, scores={"m1": 0.2},
        params_digest="aaaa" * 8,
    )
    r_altered = build_receipt(
        lane="scan", round_index=1, parent_digest="aa" * 32, next_digest="bb" * 32,
        used=["m1"], update_digests={"m1": "11" * 32}, scores={"m1": 0.2},
        params_digest="bbbb" * 8,
    )
    assert r_honest.params_digest != r_altered.params_digest
    assert r_honest.merge_digest != r_altered.merge_digest


def test_run_validator_script_rejects_unknown_and_overlap() -> None:
    """scripts/run_validator.sh refuses unknown commands and wallet-inside-data-dir mounts."""
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_validator.sh"
    if not script.is_file():
        pytest.skip("run_validator.sh is shipped in the public Honmono_io repo")
    bad_cmd = subprocess.run(
        ["bash", str(script), "bogus_subcmd"], capture_output=True, text=True, check=False,
    )
    assert bad_cmd.returncode == 2
    assert "Unknown command" in bad_cmd.stderr

    overlap = subprocess.run(
        ["bash", str(script), "run"],
        env={
            "PATH": "/usr/bin:/bin",
            "HONMONO_DATA_DIR": "/var/lib/honmono",
            "HONMONO_WALLET_DIR": "/var/lib/honmono/wallets",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert overlap.returncode == 1
    assert "must be outside read-write HONMONO_DATA_DIR" in overlap.stderr


def test_issue3_owner_cannot_replace_active_model_alone_or_mid_window(tmp_path: Path, monkeypatch) -> None:
    """Owner signature alone cannot replace round >= 1, and locked window global ignores mid-window swaps."""
    from honmono.chain.commitments import DtGlobalCommitment, OnChainCommitment
    from honmono.chain.metagraph import MetagraphSnapshot, Neuron
    from honmono.chain.wallet import DevSigner
    from honmono.dt.live import _sync_miner_global
    from honmono.dt.publisher import owner_global_pin_message, verify_api_global_entry

    owner = DevSigner("owner-hk")
    dig0 = "aa" * 32
    dig1 = "bb" * 32

    sig0 = owner.sign(owner_global_pin_message("scan", 0, dig0))
    sig1 = owner.sign(owner_global_pin_message("scan", 1, dig1))
    # Genesis round 0 accepted with owner signature:
    assert verify_api_global_entry(
        {"round": 0, "digest": dig0, "owner_signature": sig0},
        lane="scan",
        owner_hotkey=owner.address,
        allow_dev=True,
    ) == (0, dig0)
    # Active round >= 1 REFUSED with owner signature alone (no validator quorum):
    assert verify_api_global_entry(
        {"round": 1, "digest": dig1, "owner_signature": sig1},
        lane="scan",
        owner_hotkey=owner.address,
        allow_dev=True,
    ) is None

    # On live chain with quorum >= 2, owner-only on-chain dg2 for round 1 is refused:
    dg_r1 = DtGlobalCommitment.for_global("scan", 1, dig1).encode()

    class _LiveOwnerOnlyChain:
        offline = False

        def owner_hotkey(self):
            return owner.address

        def commitments(self):
            return [OnChainCommitment(owner.address, 100, dg_r1)]

        def snapshot(self, refresh: bool = False):
            del refresh
            return MetagraphSnapshot(
                netuid=140,
                block=100,
                neurons=(
                    Neuron(uid=0, hotkey="v1", stake=100.0, validator_permit=True),
                    Neuron(uid=1, hotkey="v2", stake=100.0, validator_permit=True),
                ),
            )

    monkeypatch.setattr("honmono.dt.report_api.pull_dt_globals", lambda: {})
    assert preferred_global_from_chain(_LiveOwnerOnlyChain(), Lane.SCAN) is None

    # Window-boundary locking: once window 5 starts on r0, mid-window jump to r1 stays on r0
    # until window 6!
    store = FileStore(tmp_path / "store")
    g0_dir = tmp_path / "g0"
    g1_dir = tmp_path / "g1"
    g0 = init_global(Lane.SCAN, g0_dir, seed=1, round_index=0)
    g1 = init_global(Lane.SCAN, g1_dir, seed=2, round_index=1)
    store.put_global("scan", 0, g0_dir)
    store.put_global("scan", 1, g1_dir)

    current_ann = [DtGlobalCommitment.for_global("scan", 0, g0.digest)]
    monkeypatch.setattr(
        "honmono.dt.live.preferred_global_from_chain", lambda _c, _l: current_ann[0],
    )
    synced_w5_a, _ = _sync_miner_global(store, Lane.SCAN, object(), window=5)
    assert synced_w5_a.round_index == 0
    # Mid-window global changes to r1:
    current_ann[0] = DtGlobalCommitment.for_global("scan", 1, g1.digest)
    synced_w5_b, _ = _sync_miner_global(store, Lane.SCAN, object(), window=5)
    assert synced_w5_b.round_index == 0  # Still locked to r0 for window 5!
    # Next window (window 6) picks up r1:
    synced_w6, _ = _sync_miner_global(store, Lane.SCAN, object(), window=6)
    assert synced_w6.round_index == 1


def test_issue4_majority_validator_cannot_dictate_scores() -> None:
    """60% stake validator cannot force 5.0 or 1.5 against 25% and 15% validators."""
    stakes3 = {"v1": 60.0, "v2": 25.0, "v3": 15.0}
    dig = "11" * 32

    def _mk(prop: str, sc: float):
        r = build_receipt(
            lane="scan",
            round_index=1,
            parent_digest="aa" * 32,
            next_digest="bb" * 32,
            used=["m1"],
            update_digests={"m1": dig},
            scores={"m1": sc},
            window=1,
            available_updates={"m1": dig},
            raw_scores={"m1": sc},
        )
        return replace(r, proposer=prop)

    # Exact review attack: 60% scores 5.0 (or 1.5), 25% scores -0.01, 15% scores -0.02
    for rogue in (5.0, 1.5):
        res = reconcile_inputs(
            _mk("v1", rogue), [_mk("v2", -0.01), _mk("v3", -0.02)],
            quorum=2, stake_by_hotkey=stakes3,
        )
        assert res is not None
        _digs, agreed = res
        assert agreed.get("m1", -1.0) <= 0.0

    # 2 validators with 60%/40% and extreme disagreement (1.4 vs 0.01) -> rejected
    res2 = reconcile_inputs(
        _mk("v1", 1.4), [_mk("v2", 0.01)],
        quorum=2, stake_by_hotkey={"v1": 60.0, "v2": 40.0},
    )
    assert res2 is not None
    assert "m1" not in res2[1]

    # Honest agreement across 60%/25%/15%: 0.06, 0.05, 0.04 -> accepted at ~0.05
    res_ok = reconcile_inputs(
        _mk("v1", 0.06), [_mk("v2", 0.05), _mk("v3", 0.04)],
        quorum=2, stake_by_hotkey=stakes3,
    )
    assert res_ok is not None
    assert abs(res_ok[1]["m1"] - 0.05) < 1e-4


def test_issue7_tokenless_permit_voting_uses_public_endpoints(monkeypatch) -> None:
    """Validators without HONMONO_VALIDATOR_TOKEN use public /v1/dt/receipt[s] endpoints."""
    from honmono.dt.report_api import pull_dt_receipts, push_dt_receipt

    monkeypatch.setenv("HONMONO_API_URL", "https://api.example.test")
    monkeypatch.delenv("HONMONO_VALIDATOR_TOKEN", raising=False)
    monkeypatch.delenv("HONMONO_BOOTSTRAP_TOKEN", raising=False)
    monkeypatch.delenv("HONMONO_ADMIN_TOKEN", raising=False)

    calls: list[tuple[str, str, dict | None]] = []

    def _fake_req(method: str, url: str, **kw):
        calls.append((method, url, kw.get("headers")))
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"receipts": [{"proposer": "v2"}]}
        return resp

    monkeypatch.setattr("honmono.dt.report_api._request_with_retry", _fake_req)
    assert push_dt_receipt("scan", 1, 1, "v1", {"receipt": {"proposer": "v1"}}) is True
    got = pull_dt_receipts("scan", 1, window=1)
    assert len(got) == 1
    assert calls[0][0] == "POST" and calls[0][1] == "https://api.example.test/v1/dt/receipt"
    assert calls[0][2] is None
    assert calls[1][0] == "GET" and calls[1][1] == "https://api.example.test/v1/dt/receipts"
    assert calls[1][2] is None


def test_issue9_signed_shares_and_empty_params_rejected(monkeypatch) -> None:
    """Receipts sign final shares and full settings; empty params_digest is rejected."""
    import honmono.dt.constants as const_mod
    from honmono.dt.consensus import receipt_signature_ok

    # Different shares change merge_digest even when scores match:
    r_a = build_receipt(
        lane="scan", round_index=1, parent_digest="aa" * 32, next_digest="bb" * 32,
        used=["m1", "m2"], update_digests={"m1": "11" * 32, "m2": "22" * 32},
        scores={"m1": 0.2, "m2": 0.1}, shares={"m1": 0.8, "m2": 0.2},
    )
    r_b = build_receipt(
        lane="scan", round_index=1, parent_digest="aa" * 32, next_digest="bb" * 32,
        used=["m1", "m2"], update_digests={"m1": "11" * 32, "m2": "22" * 32},
        scores={"m1": 0.2, "m2": 0.1}, shares={"m1": 0.5, "m2": 0.5},
    )
    assert r_a.merge_digest != r_b.merge_digest

    # Empty params_digest rejected by reconcile_inputs & receipt_signature_ok(require=True):
    r_valid = replace(r_a, proposer="v1")
    r_empty = replace(
        build_receipt(
            lane="scan", round_index=1, parent_digest="aa" * 32, next_digest="bb" * 32,
            used=["m1", "m2"], update_digests={"m1": "11" * 32, "m2": "22" * 32},
            scores={"m1": 0.2, "m2": 0.1}, params_digest="",
        ),
        proposer="v2",
    )
    assert receipt_signature_ok(r_empty, allow_dev=True, require=True) is False
    assert reconcile_inputs(r_valid, [r_empty], quorum=2) is None

    # scoring_params_digest covers penalties, quorum, and holdout size:
    base_d = const_mod.scoring_params_digest()
    monkeypatch.setattr(const_mod, "DT_SLASH_MISS", 0.5)
    assert const_mod.scoring_params_digest() != base_d
    monkeypatch.setattr(const_mod, "DT_SLASH_MISS", 0.75)
    monkeypatch.setattr(const_mod, "DT_HOLDOUT_N", 512)
    assert const_mod.scoring_params_digest() != base_d
