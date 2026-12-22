"""Wire DT windows to chain commitments (miner commit & global announce)."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from honmono.chain.client import Chain
from honmono.chain.commitments import DtGlobalCommitment, DtUpdateCommitment
from honmono.core.hashing import short_digest

log = logging.getLogger("honmono.dt.chain_bridge")

_VALIDATOR_IMAGE_MSG = (
    "Validator weight submission runs inside the compiled validator Docker image "
    "(bateesa/validatot:latest). Use `honmono validator run` or `./scripts/run_validator.sh`."
)


def commit_dt_update(chain: Chain, *, lane: str, round_index: int, digest: str) -> str:
    """Encode + write a ``dt1`` miner update pointer. Returns the payload."""
    payload = DtUpdateCommitment.for_update(lane, round_index, digest).encode()
    chain.commit(payload)
    log.info("committed dt1 lane=%s round=%s digest=%s…", lane, round_index, short_digest(digest))
    return payload


def announce_dt_global(chain: Chain, *, lane: str, round_index: int, digest: str) -> str:
    """Encode + write a ``dg1`` global announce (owner / publisher). Returns payload."""
    payload = DtGlobalCommitment.for_global(lane, round_index, digest).encode()
    chain.commit(payload)
    log.info("announced dg1 lane=%s round=%s digest=%s…", lane, round_index, short_digest(digest))
    return payload


def submit_dt_weights(
    chain: Chain,
    state: Any,
    shares: Mapping[str, float],
    *,
    round_index: int,
    owner: str,
    reason: str = "dt window",
) -> tuple[bool, str]:
    """Validator weight submission is packaged exclusively in the compiled validator image."""
    del chain, state, shares, round_index, owner, reason
    raise RuntimeError(_VALIDATOR_IMAGE_MSG)


def make_commit_callback(chain: Chain, *, lane: str, round_index: int):
    """Miner commit_callback that writes dt1/dt2 commitments to chain."""

    def _cb(payload_or_digest: str) -> None:
        text = (payload_or_digest or "").strip()
        if text.startswith(("dt1|", "dt2|")):
            chain.commit(text)
            return
        chain.commit(DtUpdateCommitment.for_update(lane, round_index, text).encode())

    return _cb


def make_announce_callback(chain: Chain):
    def _cb(payload: str) -> None:
        if payload:
            chain.commit(payload)

    return _cb


def make_weights_callback(
    chain: Chain,
    state: Any,
    *,
    round_index: int,
    owner: str,
):
    del chain, state, round_index, owner
    raise RuntimeError(_VALIDATOR_IMAGE_MSG)


def dual_run_active(training_mode: str) -> bool:
    """DT is always active (exam path removed)."""
    del training_mode
    return True
