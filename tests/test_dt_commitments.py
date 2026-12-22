from __future__ import annotations

import pytest

from honmono.chain.commitments import (
    CommitmentError,
    DtGlobalCommitment,
    DtUpdateCommitment,
    OnChainCommitment,
    dt_global,
    dt_updates,
)
from honmono.core.constants import COMMITMENT_MAX_BYTES
from honmono.core.hashing import SHORT_DIGEST_CHARS

DIGEST = "ab" * 32  # 64 hex
SHORT = DIGEST[:SHORT_DIGEST_CHARS]


def test_dt_update_round_trip_and_size():
    c = DtUpdateCommitment.for_update("scan", 3, DIGEST)
    text = c.encode()
    assert text == f"dt1|scan|3|{SHORT}"
    assert len(text.encode()) <= COMMITMENT_MAX_BYTES
    assert DtUpdateCommitment.decode(text) == c


def test_dt_global_round_trip_and_size():
    c = DtGlobalCommitment.for_global("photo", 0, DIGEST)
    text = c.encode()
    assert text == f"dg1|photo|0|{SHORT}"
    assert len(text.encode()) <= COMMITMENT_MAX_BYTES
    assert DtGlobalCommitment.decode(text) == c


def test_dt_update_rejects_bad_lane_and_round():
    with pytest.raises(CommitmentError):
        DtUpdateCommitment.for_update("video", 0, DIGEST)
    with pytest.raises(CommitmentError):
        DtUpdateCommitment("scan", -1, SHORT)


def test_dt_garbage_decodes_to_none():
    for raw in (
        "",
        "hello",
        "ds1|a/b|" + "a" * 40 + "|" + SHORT,
        "dt1|scan|x|" + SHORT,
        "dt1|scan|-1|" + SHORT,
        "dt1|nope|0|" + SHORT,
        "dt1|scan|0|short",
        "dg1|scan|0|short",
        "dg1|digital|no|" + SHORT,
    ):
        assert DtUpdateCommitment.decode(raw) is None
        assert DtGlobalCommitment.decode(raw) is None


def test_dt_updates_before_block_in_order():
    ok = DtUpdateCommitment.for_update("digital", 1, DIGEST).encode()
    rows = [
        OnChainCommitment("late", 150, ok),
        OnChainCommitment("z", 90, ok),
        OnChainCommitment("a", 90, ok),
        OnChainCommitment("junk", 10, "nonsense"),
        OnChainCommitment("ds", 20, "ds1|a/b|" + "c" * 40 + "|" + SHORT),
    ]
    found = dt_updates(rows, before_block=100)
    assert [e[0] for e in found] == ["a", "z"]
    assert all(isinstance(e[2], DtUpdateCommitment) for e in found)


def test_dt_global_latest_from_owner():
    early = DtGlobalCommitment.for_global("scan", 1, DIGEST).encode()
    late = DtGlobalCommitment.for_global("scan", 2, "cd" * 32).encode()
    rows = [
        OnChainCommitment("other", 10, late),
        OnChainCommitment("owner", 5, early),
        OnChainCommitment("owner", 20, late),
        OnChainCommitment("owner", 15, "dt1|scan|0|" + SHORT),
    ]
    got = dt_global(rows, "owner")
    assert got is not None
    assert got.round_index == 2
    assert got.digest == ("cd" * 32)[:SHORT_DIGEST_CHARS]
    assert dt_global(rows, "nobody") is None


def test_dt_encode_fits_chain_byte_limit():
    raw = DtUpdateCommitment.for_update("scan", 999999, DIGEST).encode().encode()
    assert len(raw) <= COMMITMENT_MAX_BYTES
    assert len(DtGlobalCommitment.for_global("digital", 0, DIGEST).encode().encode()) <= COMMITMENT_MAX_BYTES
