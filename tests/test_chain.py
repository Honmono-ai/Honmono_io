from types import SimpleNamespace

import pytest

from honmono.chain.commitments import (
    DtUpdateCommitment,
    OnChainCommitment,
    dt_updates,
)
from honmono.chain.metagraph import snapshot_from
from honmono.chain.offline import OfflineChain
from honmono.chain.sdk import decode_commitment_info
from honmono.chain.weights import U16_MAX, quantise, version_key

DIGEST = "b" * 64


def test_quantise_sums_to_full_scale_and_is_order_free():
    a = quantise({3: 0.5, 1: 0.25, 2: 0.25})
    b = quantise({2: 0.25, 3: 0.5, 1: 0.25})
    assert a == b
    assert sum(a.values) == U16_MAX
    assert quantise({1: 1, 2: 1, 3: 1}).values == (21845, 21845, 21845)


def test_quantise_drops_zero_negative_and_non_finite():
    vector = quantise({1: 0.0, 2: -1.0, 3: 1.0, 4: float("inf"), 5: float("nan")})
    assert vector.uids == (3,) and vector.values == (U16_MAX,)
    assert quantise({}).is_empty


def test_version_key():
    assert version_key("1.0.0") == 10000
    assert version_key("2.3.4") == 20304
    with pytest.raises(ValueError):
        version_key("1.0")


def test_dt_update_commitment_round_trip_and_size():
    c = DtUpdateCommitment.for_update("scan", 3, DIGEST)
    text = c.encode()
    assert text == f"dt1|scan|3|{'b' * 32}"
    assert len(text.encode()) <= 128
    assert DtUpdateCommitment.decode(text) == c


def test_garbage_commitments_decode_to_none():
    for raw in ("", "hello", "ds1|a/b|x|y", "dc1|1|2|3|4|-", "dt1|bad|0|short"):
        assert DtUpdateCommitment.decode(raw) is None


def test_dt_updates_keep_only_those_before_the_deadline_in_commit_order():
    ok = DtUpdateCommitment.for_update("scan", 1, DIGEST).encode()
    rows = [
        OnChainCommitment("late", 150, ok),
        OnChainCommitment("z", 90, ok),
        OnChainCommitment("a", 90, ok),
        OnChainCommitment("junk", 10, "nonsense"),
    ]
    found = dt_updates(rows, before_block=100)
    assert [e[0] for e in found] == ["a", "z"]


@pytest.mark.parametrize("info", [
    {"fields": [{"Raw5": "0x68656c6c6f"}]},
    {"fields": [[{"Raw5": [104, 101, 108, 108, 111]}]]},
    {"fields": [{"Raw5": [[104, 101, 108, 108, 111]]}]},
    SimpleNamespace(value={"fields": [{"Raw5": b"hello"}]}),
])
def test_commitment_info_decodes_every_shape(info):
    assert decode_commitment_info(info) == "hello"


def test_offline_chain_reads_commitments_as_of_a_block():
    chain = OfflineChain(hotkey="m1")
    chain.pin_block(10)
    chain.commit("first")
    chain.pin_block(20)
    chain.commit("second")
    assert [c.raw for c in chain.commitments(at_block=15)] == ["first"]
    assert [c.raw for c in chain.commitments()] == ["second"]


def test_snapshot_from_v11_neuron_list_and_v10_columns():
    v11 = SimpleNamespace(
        neurons=[SimpleNamespace(uid=0, hotkey="h0", coldkey="c0",
                                 total_stake=SimpleNamespace(tao=12.5), validator_permit=True),
                 SimpleNamespace(uid=1, hotkey="h1", coldkey="c1", total_stake=0)],
        validators=[],
    )
    snap = snapshot_from(v11, netuid=456, block=5)
    assert snap.uid_by_hotkey == {"h0": 0, "h1": 1}
    assert snap.find("h0").stake == 12.5 and snap.find("h0").validator_permit

    v10 = SimpleNamespace(uids=[0, 1], hotkeys=["h0", "h1"], coldkeys=["c0", "c1"],
                          S=[1.0, 2.0], validator_permit=[False, True], block=9)
    snap = snapshot_from(v10, netuid=456)
    assert snap.block == 9 and snap.find("h1").validator_permit


def test_snapshot_reads_alpha_denominated_stake():
    class AlphaBalance:
        @property
        def tao(self):
            raise RuntimeError("not TAO")

        @property
        def alpha(self):
            return 99.0

    v11 = SimpleNamespace(
        neurons=[SimpleNamespace(uid=0, hotkey="h0", coldkey="c0",
                                 total_stake=AlphaBalance(), validator_permit=False)],
        validators=[],
    )
    assert snapshot_from(v11, netuid=737, block=1).find("h0").stake == 99.0
