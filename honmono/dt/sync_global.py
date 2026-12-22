"""Keep miner/validator local weights on the latest published global θ.

Miners must rebase onto θ_{t+1} after each sync publish; training from a stale
checkpoint fails the digest sync gate and leaves them unpaid / unmerged.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from honmono.core.lanes import Lane
from honmono.dt.state import GlobalState, load_global
from honmono.dt.store import FileStore

log = logging.getLogger("honmono.dt.sync_global")


@dataclass(frozen=True, slots=True)
class GlobalSyncResult:
    state: GlobalState
    path: Path
    round_index: int
    digest: str
    source: str  # "hf" | "local" | "hf-miss"
    refreshed: bool


def _digest_matches(got: str, want: str) -> bool:
    from honmono.core.hashing import SHORT_DIGEST_CHARS

    have = (got or "").strip().lower()
    body = (want or "").strip().lower()
    if not have or not body:
        return False
    n = min(len(have), len(body), SHORT_DIGEST_CHARS)
    return n > 0 and have[:n] == body[:n]


def pull_latest_global(
    store: FileStore,
    lane: Lane | str,
    *,
    preferred_round: int | None = None,
    preferred_digest: str | None = None,
) -> GlobalSyncResult:
    """Refresh local FileStore cache from HF (if configured), then load θ.

    Always prefers the newest available round. When ``preferred_round`` is set
    (e.g. from on-chain ``dg1``), that round is pulled first. When
    ``preferred_digest`` is set, the loaded checkpoint must match that digest.
    """
    lane_obj = Lane.parse(lane)
    lane_s = lane_obj.value
    before_round: int | None
    before_digest = ""
    try:
        before_path = store.get_global(lane_s)
        before = load_global(before_path)
        before_round = int(before.round_index)
        before_digest = before.digest
    except FileNotFoundError:
        before_round = None

    source = "local"
    refreshed = False
    try:
        from honmono.dt.hf_store import maybe_hf_store

        hf = maybe_hf_store(store)
        if hf is not None:
            try:
                hf.pull_global(lane_s, preferred_round)
                source = "hf"
                refreshed = True
            except Exception as exc:  # noqa: BLE001 - keep local cache
                log.warning("HF pull_global failed for %s: %s", lane_s, exc)
                source = "hf-miss"
    except Exception as exc:  # noqa: BLE001
        log.debug("HF store unavailable: %s", exc)

    path = store.get_global(lane_s, preferred_round)
    state = load_global(path)
    if preferred_digest and not _digest_matches(state.digest, preferred_digest):
        raise FileNotFoundError(
            f"checkpoint digest {state.digest[:12]}… does not match dg1 {preferred_digest[:12]}…"
        )
    # When a dg1 round is required, refuse a checkpoint whose digest prefix mismatches later in live.
    if before_round is None or state.digest != before_digest or int(state.round_index) != before_round:
        refreshed = True
        log.info(
            "miner/validator synced global lane=%s round=%s digest=%s… source=%s",
            lane_s,
            state.round_index,
            state.digest[:12],
            source,
        )
    return GlobalSyncResult(
        state=state,
        path=path,
        round_index=int(state.round_index),
        digest=state.digest,
        source=source,
        refreshed=refreshed,
    )


def preferred_global_from_chain(chain: Any, lane: Lane | str):
    """Latest quorum-verified global pin (Issue 3 / F2).

    - Genesis ``round == 0`` may be pinned by the owner's on-chain ``dg2``/``dg1``.
    - Every non-genesis model (``round >= 1``) on live chains with ``DT_MERGE_QUORUM >= 2``
      MUST be backed by cryptographic validator quorum (signed ``pin_attestations`` or
      signed ``MergeReceipt`` quorum) — the owner alone cannot unilaterally replace θ.
    """
    from honmono.chain.commitments import DtGlobalCommitment, dt_global
    from honmono.dt.constants import DT_MERGE_QUORUM
    from honmono.dt.publisher import pin_backed_by_peers, verify_api_global_entry

    lane_s = Lane.parse(lane).value
    chain_ann = None
    owner = ""
    is_offline = bool(getattr(chain, "offline", False))
    try:
        owner = str(chain.owner_hotkey() or "")
        rows = chain.commitments()
        chain_ann = dt_global(rows, owner, lane=lane_s)
    except Exception:  # noqa: BLE001 - offline / missing owner
        chain_ann = None

    stake_map: dict[str, float] | None = None
    permits: set[str] | None = None
    try:
        snap = chain.snapshot(refresh=False)
        neurons = getattr(snap, "neurons", None) or []
        if neurons:
            stake_map = {}
            permits = set()
            for n in neurons:
                hk = str(getattr(n, "hotkey", "") or "").strip()
                if not hk:
                    continue
                if getattr(n, "stake", None) is not None:
                    stake_map[hk] = float(n.stake)
                if bool(getattr(n, "validator_permit", False)):
                    permits.add(hk)
            if not permits:
                permits = None
    except Exception:  # noqa: BLE001
        stake_map = None
        permits = None

    api_entry: dict[str, Any] | None = None
    api_verified: tuple[int, str] | None = None
    try:
        from honmono.dt.report_api import pull_dt_globals

        api_globals = pull_dt_globals()
        raw_entry = api_globals.get(lane_s)
        if isinstance(raw_entry, dict):
            api_entry = raw_entry
            # F10: On live chains, NEVER accept validator-signed API globals when the
            # validator permit list could not be read from the metagraph.
            if not is_offline and permits is None:
                log.warning(
                    "skipping API global for %s: metagraph validator_permits unavailable (F10)",
                    lane_s,
                )
            else:
                api_verified = verify_api_global_entry(
                    api_entry,
                    lane=lane_s,
                    owner_hotkey=owner,
                    quorum=DT_MERGE_QUORUM,
                    stake_by_hotkey=stake_map,
                    validator_permits=permits,
                    allow_dev=is_offline,
                )
    except Exception:  # noqa: BLE001
        api_entry = None
        api_verified = None

    # Issue 3: On live chains, refuse an owner-only on-chain dg2 for round >= 1 unless
    # validator quorum independently backs that exact (round, digest).
    if chain_ann is not None and int(chain_ann.round_index) >= 1 and not is_offline:
        quorum_backed = False
        if api_entry is not None and permits is not None:
            quorum_backed = pin_backed_by_peers(
                api_entry,
                lane=lane_s,
                round_index=int(chain_ann.round_index),
                digest=str(chain_ann.digest),
                quorum=DT_MERGE_QUORUM,
                stake_by_hotkey=stake_map,
                validator_permits=permits,
                allow_dev=False,
            )
        if not quorum_backed:
            log.warning(
                "refusing owner-only on-chain dg2 for lane=%s round=%s digest=%s… "
                "(no validator quorum backing; Issue 3)",
                lane_s,
                chain_ann.round_index,
                str(chain_ann.digest)[:16],
            )
            chain_ann = None

    if api_verified is not None:
        api_round, api_digest = api_verified
        if chain_ann is None or api_round > int(chain_ann.round_index):
            return DtGlobalCommitment.for_global(lane_s, api_round, api_digest)

    return chain_ann


def preferred_round_from_chain(chain: Any, lane: Lane | str) -> int | None:
    """Read latest owner ``dg1`` for this lane; return its round if present."""
    announced = preferred_global_from_chain(chain, lane)
    return None if announced is None else int(announced.round_index)


def resolve_miner_uid(chain: Any, hotkey: str, *, refresh: bool = True) -> int:
    """Map wallet hotkey → metagraph UID. Raises ``LookupError`` if unregistered."""
    key = (hotkey or "").strip()
    if not key:
        raise LookupError("empty hotkey — cannot resolve miner UID")
    snapshot = chain.snapshot(refresh=refresh)
    neuron = snapshot.find(key)
    if neuron is None:
        raise LookupError(
            f"hotkey {key[:16]}… not registered on netuid={getattr(snapshot, 'netuid', '?')}"
        )
    return int(neuron.uid)


def uid_map_from_chain(chain: Any, *, refresh: bool = True) -> dict[str, int]:
    """Full hotkey → metagraph UID map for leaderboards / validator reports."""
    try:
        snapshot = chain.snapshot(refresh=refresh)
    except Exception:  # noqa: BLE001
        return {}
    out: dict[str, int] = {}
    neurons = getattr(snapshot, "neurons", None) or []
    for neuron in neurons:
        hk = str(getattr(neuron, "hotkey", "") or "").strip()
        if not hk:
            continue
        try:
            out[hk] = int(neuron.uid)
        except (TypeError, ValueError):
            continue
    return out
