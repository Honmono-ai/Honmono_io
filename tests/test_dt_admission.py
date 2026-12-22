"""Anti-Sybil / anti-copy admission gates."""

from __future__ import annotations

import torch

from honmono.dt.admission import (
    cosine_similarity,
    filter_duplicate_updates,
    filter_one_per_coldkey,
    tensors_digest,
)
from honmono.dt.update import UpdateManifest, WeightUpdate


def _upd(hotkey: str, scale: float = 1.0) -> WeightUpdate:
    tensors = {
        "w": torch.ones(4) * float(scale),
        "b": torch.zeros(2),
    }
    return WeightUpdate(
        UpdateManifest(
            hotkey=hotkey,
            lane="scan",
            round_index=0,
            global_digest="abc",
            kind="delta",
            sync_sample=[1.0, 2.0],
        ),
        tensors,
    )


def test_one_per_coldkey_keeps_best_only():
    ranked = ["a", "b", "c"]
    cold = {"a": "cold1", "b": "cold1", "c": "cold2"}
    kept, blocked = filter_one_per_coldkey(ranked, coldkey_by_hotkey=cold)
    assert kept == ["a", "c"]
    assert blocked == ["b"]


def test_duplicate_digest_blocked():
    a = _upd("alice", 1.0)
    b = _upd("bob", 1.0)  # identical tensors
    assert tensors_digest(a.tensors) == tensors_digest(b.tensors)
    kept, blocked, meta = filter_duplicate_updates(
        [a, b], score_by_hotkey={"alice": 2.0, "bob": 1.0},
    )
    assert len(kept) == 1
    assert kept[0].manifest.hotkey == "alice"
    assert blocked == ["bob"]
    assert meta["digests"]["alice"]


def test_near_clone_cosine_blocked():
    a = _upd("alice", 1.0)
    b = _upd("bob", 1.0000001)
    assert cosine_similarity(a.tensors, b.tensors) >= 0.999
    kept, blocked, _ = filter_duplicate_updates(
        [a, b], score_by_hotkey={"alice": 1.0, "bob": 0.5}, cosine_threshold=0.999,
    )
    assert len(kept) == 1
    assert "bob" in blocked
