"""Gauntlet scoring: OpenSkill-lite, binary MA, sync, PoC, payouts."""

from pathlib import Path

from honmono.dt.gauntlet import (
    PeerState,
    apply_slashes,
    final_score,
    gauntlet_payout,
    load_peers,
    ordinal,
    poc_ratio,
    power_normalize,
    save_peers,
    sync_score,
    update_binary_ma,
    update_openskill,
)
from honmono.dt.update import UpdateManifest


def test_openskill_ranking_updates_ordinals():
    peers = {
        "a": PeerState(hotkey="a"),
        "b": PeerState(hotkey="b"),
        "c": PeerState(hotkey="c"),
    }
    before_mu = {hk: p.mu for hk, p in peers.items()}
    # a best, then b, then c
    update_openskill(peers, ["a", "b", "c"])
    assert peers["a"].mu > before_mu["a"]
    assert peers["c"].mu < before_mu["c"]
    assert ordinal(peers["a"]) > ordinal(peers["c"])


def test_power_normalize_sums_to_one():
    scores = {"a": 2.0, "b": 1.0, "c": -0.5, "d": 0.0}
    out = power_normalize(scores, power=2.0)
    assert abs(sum(out.values()) - 1.0) < 1e-9
    assert out["c"] == 0.0
    assert out["d"] == 0.0
    assert out["a"] > out["b"] > 0.0


def test_slash_reduces_score():
    peer = PeerState(hotkey="x", mu=30.0, sigma=5.0, binary_ma=1.0, sync_score=1.0)
    before = final_score(peer)
    apply_slashes(peer, missed_put=True, bad_sync=True)
    after = final_score(peer)
    assert after < before
    assert peer.binary_ma < 1.0
    assert peer.sync_score < 1.0


def test_final_score_zero_when_binary_ma_zero():
    peer = PeerState(hotkey="z", mu=40.0, sigma=2.0, binary_ma=0.0)
    assert final_score(peer) == 0.0


def test_binary_ma_and_poc_ratio():
    peer = PeerState(hotkey="m", binary_ma=0.5)
    update_binary_ma(peer, score=1.0, alpha=1.0)
    assert peer.binary_ma == 1.0
    update_binary_ma(peer, score=-0.1, alpha=1.0)
    assert peer.binary_ma == 0.0
    assert 0.0 <= poc_ratio(0.4, 0.2) <= 1.0
    assert poc_ratio(0.0, 0.5) == 0.0
    assert poc_ratio(0.3, 0.0) == 0.0
    assert poc_ratio(0.3, -0.1) == 0.0


def test_sync_score_close_vs_far():
    global_w = {"w0": [1.0, 2.0, 3.0], "w1": [4.0]}
    close = {"w0": [1.0, 2.0, 3.0], "w1": [4.0]}
    far = {"w0": [99.0, 99.0, 99.0], "w1": [99.0]}
    assert sync_score(global_w, close, sample_keys=2, seed=0) == 1.0
    assert sync_score(global_w, far, sample_keys=2, seed=0) < 1.0


def test_gauntlet_payout_and_persist(tmp_path: Path):
    peers: dict[str, PeerState] = {}
    payout = gauntlet_payout(
        peers,
        {"alice": 0.5, "bob": 0.1},
        sync_scores={"alice": 1.0, "bob": 1.0},
        poc_scores={"alice": 1.0, "bob": 0.8},
        round_index=3,
    )
    assert abs(sum(payout.values()) - 1.0) < 1e-9
    assert payout["alice"] >= payout["bob"]
    path = tmp_path / "peers.json"
    save_peers(path, peers)
    loaded = load_peers(path)
    assert loaded["alice"].last_active_round == 3
    assert abs(loaded["alice"].mu - peers["alice"].mu) < 1e-9


def test_gauntlet_pays_only_top_10():
    peers: dict[str, PeerState] = {}
    scores = {f"m{i}": float(20 - i) for i in range(15)}  # m0 best … m14 worst
    payout = gauntlet_payout(peers, scores, top_k=10, update_ratings=True)
    paid = [hk for hk, w in payout.items() if w > 0]
    assert len(paid) == 10
    assert abs(sum(payout.values()) - 1.0) < 1e-9
    assert "m0" in paid and "m9" in paid
    assert payout.get("m10", 0.0) == 0.0
    assert payout.get("m14", 0.0) == 0.0
    assert payout["m0"] > payout["m9"]


def test_update_manifest_optional_fields_roundtrip():
    rich = UpdateManifest(
        hotkey="hk",
        lane="scan",
        round_index=2,
        global_digest="abc",
        kind="delta",
        data_shard_id=7,
        sync_sample=[0.1, 0.2, 0.3],
    )
    back = UpdateManifest.from_dict(rich.to_dict())
    assert back.data_shard_id == 7
    assert back.sync_sample == [0.1, 0.2, 0.3]

    legacy = UpdateManifest.from_dict(
        {"hotkey": "h", "lane": "photo", "round": 1, "global_digest": "d", "kind": "full"}
    )
    assert legacy.data_shard_id is None
    assert legacy.sync_sample is None
    assert "data_shard_id" not in legacy.to_dict()
