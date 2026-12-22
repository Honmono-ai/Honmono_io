"""P0: sealed holdout rotation, merge quorum, metagraph UID resolve."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from honmono.chain.metagraph import MetagraphSnapshot, Neuron
from honmono.core.lanes import Lane
from honmono.dt.consensus import build_receipt, decide_publish
from honmono.dt.holdout import holdout_batches_for_validator, load_sealed_holdout_items
from honmono.dt.sync_global import resolve_miner_uid


def test_decide_publish_quorum_and_diverge():
    local = build_receipt(
        lane="scan",
        round_index=1,
        parent_digest="aa" * 32,
        next_digest="bb" * 32,
        used=["m1"],
        update_digests={"m1": "11" * 32},
        scores={"m1": 0.5},
    )
    peer_ok = build_receipt(
        lane="scan",
        round_index=1,
        parent_digest="aa" * 32,
        next_digest="bb" * 32,
        used=["m1"],
        update_digests={"m1": "11" * 32},
        scores={"m1": 0.5},
    )
    peer_bad = build_receipt(
        lane="scan",
        round_index=1,
        parent_digest="aa" * 32,
        next_digest="cc" * 32,
        used=["m1"],
        update_digests={"m1": "22" * 32},
        scores={"m1": 0.1},
    )
    assert decide_publish(local, [], quorum=1) == "publish"
    assert decide_publish(local, [], quorum=2) == "await"
    assert decide_publish(local, [peer_ok], quorum=2) == "publish"
    # V2: 1 vs 1 awaits while more peers can report; diverges once all peers reported or at deadline.
    assert decide_publish(local, [peer_bad], quorum=2) == "await"
    assert decide_publish(local, [peer_bad], quorum=2, total_validators=2) == "diverge"
    assert decide_publish(local, [peer_bad], quorum=2, deadline_reached=True) == "diverge"


def test_holdout_rotation_uses_sealed_tree(tmp_path: Path, monkeypatch):
    from PIL import Image

    root = tmp_path / "holdout"
    for name, forged in (("ok", False), ("bad", True)):
        folder = root / "scan" / ("forged" if forged else "authentic")
        folder.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 32), (10, 10, 10) if forged else (200, 200, 200)).save(
            folder / f"{name}.jpg"
        )
    monkeypatch.setenv("HONMONO_DT_HOLDOUT_ROOT", str(root))
    monkeypatch.setenv("HONMONO_DT_HOLDOUT_SECRET", "secret-a")
    monkeypatch.setenv("HONMONO_DT_HOLDOUT_N", "2")
    # Re-import constants used at call time via env re-read — holdout reads Final at import.
    # Call path uses DT_HOLDOUT_* from constants module; patch those.
    import honmono.dt.constants as const_mod
    import honmono.dt.holdout as holdout_mod

    monkeypatch.setattr(const_mod, "DT_HOLDOUT_ROOT", str(root))
    monkeypatch.setattr(const_mod, "DT_HOLDOUT_SECRET", "secret-a")
    monkeypatch.setattr(const_mod, "DT_HOLDOUT_N", 2)
    monkeypatch.setattr(holdout_mod, "DT_HOLDOUT_ROOT", str(root))
    monkeypatch.setattr(holdout_mod, "DT_HOLDOUT_SECRET", "secret-a")
    monkeypatch.setattr(holdout_mod, "DT_HOLDOUT_N", 2)

    items0 = load_sealed_holdout_items(Lane.SCAN, round_index=0)
    items1 = load_sealed_holdout_items(Lane.SCAN, round_index=1)
    assert len(items0) >= 1
    batches = holdout_batches_for_validator(
        Lane.SCAN, round_index=0, allow_synthetic=False, size=32, batch_size=1,
    )
    assert batches
    # Different rounds may reorder; both non-empty is enough for P0.
    assert len(items1) >= 1


def test_resolve_miner_uid_from_metagraph():
    chain = MagicMock()
    chain.snapshot.return_value = MetagraphSnapshot(
        netuid=737,
        block=1,
        neurons=(Neuron(uid=2, hotkey="5MinerHotkey"), Neuron(uid=1, hotkey="5Val")),
    )
    assert resolve_miner_uid(chain, "5MinerHotkey") == 2
    try:
        resolve_miner_uid(chain, "5Missing")
        raised = False
    except LookupError:
        raised = True
    assert raised
