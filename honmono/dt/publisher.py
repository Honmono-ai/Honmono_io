"""Option 1 quorum publisher & cryptographic verification of published globals (F2).

Lives inside ``honmono-subnet`` so validators, auditors, and ``honmono-api`` run
and inspect the exact same quorum-verification and deterministic merge code.
"""

from __future__ import annotations

import logging
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from honmono.core.lanes import Lane
from honmono.dt.consensus import MergeReceipt, receipt_signature_ok
from honmono.dt.constants import (
    DT_GLOBAL_VERIFY_ATOL,
    DT_MERGE_QUORUM,
    DT_MIN_QUORUM_STAKE_FRACTION,
    DT_QUORUM_STAKE_FRACTION,
    GLOBAL_WEIGHTS,
)

log = logging.getLogger("honmono.dt.publisher")


def verify_quorum_receipts(
    receipts: Sequence[MergeReceipt | Mapping[str, Any]],
    *,
    lane: str,
    round_index: int,
    quorum: int = DT_MERGE_QUORUM,
    stake_by_hotkey: Mapping[str, float] | None = None,
    validator_permits: set[str] | None = None,
    stake_fraction: float = DT_QUORUM_STAKE_FRACTION,
    min_permit_stake_fraction: float = DT_MIN_QUORUM_STAKE_FRACTION,
    allow_dev: bool = False,
    require_signed: bool = True,
) -> tuple[str, list[str], list[MergeReceipt]] | None:
    """Cryptographically verify signed validator receipts and check quorum (F2/F3).

    Returns ``(winning_merge_digest, agreeing_proposers, agreeing_receipts)`` when:
    - Each counted receipt has a valid signature from its ``proposer`` hotkey,
    - ``proposer`` holds a validator permit (when ``validator_permits`` is provided),
    - At least ``quorum`` distinct proposers agree on the same ``merge_digest`` for
      ``(lane, round_index)``,
    - Agreeing stake exceeds half of reported stake (and ``>= stake_fraction``), and
    - Agreeing stake meets ``min_permit_stake_fraction`` of total permit stake (F3 floor).
    """
    lane_norm = Lane.parse(lane).value
    q = max(1, int(quorum))

    parsed: list[MergeReceipt] = []
    seen_proposers: set[str] = set()
    for item in receipts:
        if isinstance(item, MergeReceipt):
            r = item
        elif isinstance(item, Mapping):
            inner = item.get("receipt") if isinstance(item.get("receipt"), Mapping) else item
            r = MergeReceipt.from_dict(inner)
            if not r.proposer and item.get("proposer"):
                r = MergeReceipt.from_dict({**dict(inner), "proposer": str(item["proposer"])})
        else:
            continue
        if r.lane != lane_norm or int(r.round_index) != int(round_index):
            continue
        if not r.proposer or r.proposer in seen_proposers:
            continue
        if validator_permits is not None and r.proposer not in validator_permits:
            continue
        if not receipt_signature_ok(r, allow_dev=allow_dev, require=require_signed):
            continue
        seen_proposers.add(r.proposer)
        parsed.append(r)

    if len(parsed) < q:
        return None

    use_stake = bool(stake_by_hotkey and any(r.proposer in stake_by_hotkey for r in parsed))
    buckets_w: dict[str, float] = {}
    buckets_r: dict[str, list[MergeReceipt]] = {}
    for r in parsed:
        key = r.merge_digest.lower()
        if not key:
            continue
        w = max(0.0, float((stake_by_hotkey or {}).get(r.proposer, 0.0))) if use_stake else 1.0
        buckets_w[key] = buckets_w.get(key, 0.0) + w
        buckets_r.setdefault(key, []).append(r)
    if not buckets_w:
        return None

    winner = max(buckets_w, key=lambda k: (buckets_w[k], len(buckets_r[k])))
    win_rows = buckets_r[winner]
    win_w = buckets_w[winner]
    reported_w = sum(buckets_w.values())
    if len(win_rows) < q or reported_w <= 0.0:
        return None
    if not (win_w > reported_w / 2.0 and (win_w / reported_w) >= float(stake_fraction) - 1e-12):
        return None

    # F3 floor: prevent a tiny stake cabal from publishing when permit stakes are known.
    if use_stake and stake_by_hotkey and float(min_permit_stake_fraction) > 0.0:
        if validator_permits:
            total_permit_stake = sum(
                max(0.0, float(stake_by_hotkey.get(hk, 0.0))) for hk in validator_permits
            )
        else:
            total_permit_stake = sum(max(0.0, float(v)) for v in stake_by_hotkey.values())
        floor = float(min_permit_stake_fraction) - 1e-12
        if total_permit_stake > 0.0 and (win_w / total_permit_stake) < floor:
            return None

    return winner, [r.proposer for r in win_rows], win_rows


def owner_global_pin_message(lane: str, round_index: int, digest: str) -> bytes:
    """Canonical payload for an owner-signed API global pin (F2)."""
    return f"dg:{Lane.parse(lane).value}:{int(round_index)}:{str(digest).strip().lower()}".encode()


def validator_pin_attestation_message(lane: str, round_index: int, digest: str) -> bytes:
    """Canonical payload signed by a validator attesting to a verified published global θ (G2)."""
    return f"dg-pin:{Lane.parse(lane).value}:{int(round_index)}:{str(digest).strip().lower()}".encode()


def sign_pin_attestation(lane: str, round_index: int, digest: str, signer: Any) -> dict[str, Any]:
    """Sign a validator attestation binding ``(lane, round_index, digest)`` after verification (G2)."""
    lane_s = Lane.parse(lane).value
    dig_s = str(digest).strip().lower()
    proposer = str(getattr(signer, "address", "") or "")
    sig = signer.sign(validator_pin_attestation_message(lane_s, int(round_index), dig_s))
    return {
        "lane": lane_s,
        "round": int(round_index),
        "digest": dig_s,
        "proposer": proposer,
        "signature": sig,
    }


def _digest_prefix_matches(candidate: str, target: str) -> bool:
    a = (candidate or "").strip().lower()
    b = (target or "").strip().lower()
    if len(a) < 16 or len(b) < 16:
        return False
    n = min(len(a), len(b))
    return a[:n] == b[:n]


def _meets_quorum_stake_and_floor(
    proposers: Sequence[str],
    *,
    reported_proposers: Sequence[str],
    quorum: int,
    stake_by_hotkey: Mapping[str, float] | None,
    validator_permits: set[str] | None,
    stake_fraction: float,
    min_permit_stake_fraction: float,
) -> bool:
    q = max(1, int(quorum))
    unique = list(dict.fromkeys(proposers))
    if len(unique) < q:
        return False
    use_stake = bool(stake_by_hotkey and any(p in stake_by_hotkey for p in reported_proposers))
    if not use_stake:
        reported_n = max(len(set(reported_proposers)), len(unique))
        return len(unique) > reported_n / 2.0 and (len(unique) / reported_n) >= float(stake_fraction) - 1e-12
    assert stake_by_hotkey is not None
    win_w = sum(max(0.0, float(stake_by_hotkey.get(hk, 0.0))) for hk in unique)
    rep_w = sum(max(0.0, float(stake_by_hotkey.get(hk, 0.0))) for hk in set(reported_proposers))
    if rep_w <= 0.0:
        return False
    if not (win_w > rep_w / 2.0 and (win_w / rep_w) >= float(stake_fraction) - 1e-12):
        return False
    if float(min_permit_stake_fraction) > 0.0:
        if validator_permits:
            total_permit_stake = sum(
                max(0.0, float(stake_by_hotkey.get(hk, 0.0))) for hk in validator_permits
            )
        else:
            total_permit_stake = sum(max(0.0, float(v)) for v in stake_by_hotkey.values())
        floor = float(min_permit_stake_fraction) - 1e-12
        if total_permit_stake > 0.0 and (win_w / total_permit_stake) < floor:
            return False
    return True


def verify_pin_attestations(
    attestations: Sequence[Mapping[str, Any]],
    *,
    lane: str,
    round_index: int,
    digest: str,
    quorum: int = DT_MERGE_QUORUM,
    stake_by_hotkey: Mapping[str, float] | None = None,
    validator_permits: set[str] | None = None,
    stake_fraction: float = DT_QUORUM_STAKE_FRACTION,
    min_permit_stake_fraction: float = DT_MIN_QUORUM_STAKE_FRACTION,
    allow_dev: bool = False,
) -> list[str] | None:
    """Verify a quorum of validator pin attestations over ``(lane, round_index, digest)`` (G2)."""
    from honmono.chain.wallet import verify

    lane_s = Lane.parse(lane).value
    msg = validator_pin_attestation_message(lane_s, int(round_index), digest)
    valid_proposers: list[str] = []
    seen: set[str] = set()
    for item in attestations:
        if not isinstance(item, Mapping):
            continue
        prop = str(item.get("proposer") or "").strip()
        sig = str(item.get("signature") or "").strip()
        if not prop or not sig or prop in seen:
            continue
        if validator_permits is not None and prop not in validator_permits:
            continue
        try:
            if verify(prop, msg, sig, allow_dev=allow_dev):
                seen.add(prop)
                valid_proposers.append(prop)
        except Exception:  # noqa: BLE001
            continue
    if _meets_quorum_stake_and_floor(
        valid_proposers,
        reported_proposers=valid_proposers,
        quorum=quorum,
        stake_by_hotkey=stake_by_hotkey,
        validator_permits=validator_permits,
        stake_fraction=stake_fraction,
        min_permit_stake_fraction=min_permit_stake_fraction,
    ):
        return valid_proposers
    return None


def verify_api_global_entry(
    entry: Mapping[str, Any],
    *,
    lane: str,
    owner_hotkey: str = "",
    quorum: int = DT_MERGE_QUORUM,
    stake_by_hotkey: Mapping[str, float] | None = None,
    validator_permits: set[str] | None = None,
    allow_dev: bool = False,
) -> tuple[int, str] | None:
    """Verify an API ``/v1/dt/globals`` entry before trusting it over on-chain ``dg2`` (F2/G2).

    Accepts ONLY if:
    1. Valid ``owner_signature`` by ``owner_hotkey`` over ``dg:{lane}:{round}:{digest}``, OR
    2. Valid quorum of signed validator ``pin_attestations`` over ``dg-pin:{lane}:{round}:{digest}``, OR
    3. Valid quorum of whole-receipt-signed validator ``receipts`` for ``(lane, round - 1)``
       where the agreeing receipts whose signed ``next_digest`` matches ``digest`` themselves
       meet count quorum, stake majority, and the 20% permit-stake floor.
    """
    if not isinstance(entry, Mapping):
        return None
    lane_s = Lane.parse(lane).value
    try:
        api_round = int(entry.get("round") if entry.get("round") is not None else -1)
    except (TypeError, ValueError):
        return None
    api_digest = str(entry.get("digest") or "").strip().lower()
    if api_round < 0 or len(api_digest) < 16:
        return None

    # Path A: owner hotkey cryptographic signature over (lane, round, digest).
    owner_sig = str(entry.get("owner_signature") or "").strip()
    if owner_sig and owner_hotkey:
        try:
            from honmono.chain.wallet import verify

            if verify(
                owner_hotkey,
                owner_global_pin_message(lane_s, api_round, api_digest),
                owner_sig,
                allow_dev=allow_dev,
            ):
                # F10: Make any owner-only override loudly visible when not backed by validator quorum.
                if not pin_backed_by_peers(
                    entry,
                    lane=lane_s,
                    round_index=api_round,
                    digest=api_digest,
                    quorum=quorum,
                    stake_by_hotkey=stake_by_hotkey,
                    validator_permits=validator_permits,
                    allow_dev=allow_dev,
                ):
                    log.warning(
                        "OWNER OVERRIDE: accepted owner-signed global lane=%s round=%s digest=%s… "
                        "without validator quorum backing (F10)",
                        lane_s,
                        api_round,
                        api_digest[:16],
                    )
                return api_round, api_digest
        except Exception:  # noqa: BLE001
            pass

    # Path B: quorum of explicit validator pin attestations over (lane, round, digest).
    raw_attestations = entry.get("pin_attestations")
    if isinstance(raw_attestations, list) and raw_attestations:
        attested = verify_pin_attestations(
            raw_attestations,
            lane=lane_s,
            round_index=api_round,
            digest=api_digest,
            quorum=quorum,
            stake_by_hotkey=stake_by_hotkey,
            validator_permits=validator_permits,
            allow_dev=allow_dev,
        )
        if attested is not None:
            return api_round, api_digest

    # Path C: quorum of whole-receipt-signed validator MergeReceipts for (lane, round - 1)
    # whose signed next_digest (covered by sr25519 signature) matches api_digest.
    raw_receipts = entry.get("receipts")
    if api_round >= 1 and isinstance(raw_receipts, list) and raw_receipts:
        verified = verify_quorum_receipts(
            raw_receipts,
            lane=lane_s,
            round_index=api_round - 1,
            quorum=quorum,
            stake_by_hotkey=stake_by_hotkey,
            validator_permits=validator_permits,
            allow_dev=allow_dev,
            require_signed=True,
        )
        if verified is not None:
            _merge_digest, all_agreeing_proposers, agreeing = verified
            digest_matching_proposers = [
                r.proposer
                for r in agreeing
                if _digest_prefix_matches(r.next_digest, api_digest)
            ]
            if _meets_quorum_stake_and_floor(
                digest_matching_proposers,
                reported_proposers=all_agreeing_proposers,
                quorum=quorum,
                stake_by_hotkey=stake_by_hotkey,
                validator_permits=validator_permits,
                stake_fraction=DT_QUORUM_STAKE_FRACTION,
                min_permit_stake_fraction=DT_MIN_QUORUM_STAKE_FRACTION,
            ):
                return api_round, api_digest

    return None


def pin_backed_by_peers(
    entry: Mapping[str, Any] | None,
    *,
    lane: str,
    round_index: int,
    digest: str,
    exclude_hotkey: str = "",
    quorum: int = DT_MERGE_QUORUM,
    stake_by_hotkey: Mapping[str, float] | None = None,
    validator_permits: set[str] | None = None,
    allow_dev: bool = False,
) -> bool:
    """True ONLY when OTHER validators (excluding ``exclude_hotkey``) form a quorum backing
    ``(lane, round_index, digest)`` via signed pin attestations or signed receipts (I1).

    An owner signature or dg2 alone does NOT satisfy peer backing; without independent
    validator quorum backing the pinned θ, a disagreeing validator keeps refusing it.
    """
    if not isinstance(entry, Mapping):
        return False
    lane_s = Lane.parse(lane).value
    want_digest = str(digest or "").strip().lower()
    if len(want_digest) < 16:
        return False
    excluded = (exclude_hotkey or "").strip()

    # Check 1: Other validators' signed pin attestations for (lane, round_index, digest).
    raw_atts = entry.get("pin_attestations")
    if isinstance(raw_atts, list) and raw_atts:
        other_atts = [
            a for a in raw_atts
            if isinstance(a, Mapping) and str(a.get("proposer") or "").strip() != excluded
        ]
        if other_atts:
            attested = verify_pin_attestations(
                other_atts,
                lane=lane_s,
                round_index=int(round_index),
                digest=want_digest,
                quorum=quorum,
                stake_by_hotkey=stake_by_hotkey,
                validator_permits=validator_permits,
                allow_dev=allow_dev,
            )
            if attested is not None:
                return True

    # Check 2: Other validators' whole-receipt-signed receipts for (lane, round_index - 1)
    # whose signed next_digest matches digest.
    raw_receipts = entry.get("receipts")
    if int(round_index) >= 1 and isinstance(raw_receipts, list) and raw_receipts:
        other_receipts = []
        for item in raw_receipts:
            if isinstance(item, MergeReceipt):
                prop = item.proposer
            elif isinstance(item, Mapping):
                inner = item.get("receipt") if isinstance(item.get("receipt"), Mapping) else item
                prop = str(item.get("proposer") or inner.get("proposer") or "").strip()
            else:
                continue
            if excluded and prop == excluded:
                continue
            other_receipts.append(item)
        if other_receipts:
            verified = verify_quorum_receipts(
                other_receipts,
                lane=lane_s,
                round_index=int(round_index) - 1,
                quorum=quorum,
                stake_by_hotkey=stake_by_hotkey,
                validator_permits=validator_permits,
                allow_dev=allow_dev,
                require_signed=True,
            )
            if verified is not None:
                _merge_digest, all_agreeing, agreeing = verified
                matching = [
                    r.proposer for r in agreeing if _digest_prefix_matches(r.next_digest, want_digest)
                ]
                if _meets_quorum_stake_and_floor(
                    matching,
                    reported_proposers=all_agreeing,
                    quorum=quorum,
                    stake_by_hotkey=stake_by_hotkey,
                    validator_permits=validator_permits,
                    stake_fraction=DT_QUORUM_STAKE_FRACTION,
                    min_permit_stake_fraction=DT_MIN_QUORUM_STAKE_FRACTION,
                ):
                    return True

    return False


def verify_global_matches_pending(
    synced_state: Any,
    pending_dir: Path | None,
    *,
    atol: float = DT_GLOBAL_VERIFY_ATOL,
) -> tuple[bool, float]:
    """Compare a newly synced global θ against this validator's own local pending merge (F2)."""
    if pending_dir is None or not Path(pending_dir).is_dir():
        return True, 0.0
    from honmono.dt.state import load_global

    local_state = load_global(Path(pending_dir))
    if set(synced_state.weights.keys()) != set(local_state.weights.keys()):
        return False, float("inf")
    max_diff = 0.0
    for key, t_sync in synced_state.weights.items():
        t_loc = local_state.weights[key]
        if tuple(t_sync.shape) != tuple(t_loc.shape):
            return False, float("inf")
        diff = float((t_sync.float() - t_loc.float()).abs().max().item())
        if diff > max_diff:
            max_diff = diff
    return max_diff <= float(atol), max_diff


def execute_quorum_publish(
    *,
    lane: str,
    round_index: int,
    receipts: Sequence[MergeReceipt | Mapping[str, Any]],
    store_root: Path,
    hf_repo: str,
    hf_token: str,
    quorum: int = DT_MERGE_QUORUM,
    stake_by_hotkey: Mapping[str, float] | None = None,
    validator_permits: set[str] | None = None,
    require_signed: bool = True,
    allow_dev: bool = False,
    run_smoke: bool = True,
    allow_drop_missing: bool = True,
) -> dict[str, Any]:
    """Auditable Option 1 publisher: verify quorum receipts, merge verified deltas, smoke-test, push HF.

    F3 hardening:
    - Isolates remote update downloads into a clean temp workspace per run so stale cached
      files on disk never poison or halt a publish.
    - When ``allow_drop_missing=True`` and a miner deletes its update after scoring, drops
      the missing hotkey deterministically and merges the remaining verified updates instead
      of letting one griefer stall the entire lane.
    """
    from honmono.dt.admission import tensors_digest
    from honmono.dt.aggregate import aggregate_updates
    from honmono.dt.determinism import pin_determinism
    from honmono.dt.hf_store import HfDtStore
    from honmono.dt.materialize import materialize_serving_package, smoke_serving_package
    from honmono.dt.state import load_global
    from honmono.dt.store import FileStore
    from honmono.dt.update import load_update

    pin_determinism()
    lane_obj = Lane.parse(lane)
    verified = verify_quorum_receipts(
        receipts,
        lane=lane_obj.value,
        round_index=int(round_index),
        quorum=quorum,
        stake_by_hotkey=stake_by_hotkey,
        validator_permits=validator_permits,
        allow_dev=allow_dev,
        require_signed=require_signed,
    )
    if verified is None:
        raise ValueError(f"quorum receipt verification failed for {lane_obj.value} r{round_index}")
    merge_digest, proposers, agreeing = verified
    chosen = max(agreeing, key=lambda r: len(r.update_repos))

    store = FileStore(Path(store_root))
    hf = HfDtStore(store, repo=hf_repo, token=hf_token or None) if hf_repo else None

    parent_digest = chosen.parent_digest.strip().lower()
    if hf is not None:
        try:
            store.get_global(lane_obj.value, int(round_index))
        except FileNotFoundError:
            hf.pull_global(lane_obj.value, int(round_index))
    parent_dir = store.get_global(lane_obj.value, int(round_index))
    parent_state = load_global(parent_dir)
    if parent_digest and parent_state.digest.lower() != parent_digest:
        raise ValueError(
            f"parent digest mismatch: local {parent_state.digest[:12]} vs receipt {parent_digest[:12]}"
        )
    expected_bytes = (
        (parent_dir / GLOBAL_WEIGHTS).stat().st_size
        if (parent_dir / GLOBAL_WEIGHTS).is_file()
        else None
    )

    used = list(chosen.used)
    if not used:
        raise ValueError("agreed receipt has no used updates")
    want_digests = {h: d.lower() for h, d in chosen.update_digests}
    scores_map = {h: float(s) for h, s in chosen.scores}
    repos_map: dict[str, str] = {}
    for rec in agreeing:
        for h, repo in rec.update_repos:
            if repo and h not in repos_map:
                repos_map[h] = repo

    updates = []
    hotkeys = []
    dropped_missing: list[str] = []
    with tempfile.TemporaryDirectory(prefix="honmono-pub-") as tmp:
        # F3: Fresh per-run scratch store for remote pulls so old local files never cause collisions.
        scratch_store = FileStore(Path(tmp) / "scratch")
        for hk in sorted(used):
            up_dir: Path | None = None
            local_cand = store._update_dir(lane_obj.value, int(round_index), hk)  # noqa: SLF001
            if local_cand.is_dir():
                try:
                    cand_upd = load_update(local_cand)
                    want_dig = want_digests.get(hk)
                    if not want_dig or tensors_digest(cand_upd.tensors).lower() == want_dig:
                        up_dir = local_cand
                except Exception:  # noqa: BLE001
                    up_dir = None
            if up_dir is None:
                repo = repos_map.get(hk, "")
                if repo:
                    try:
                        puller = HfDtStore(
                            scratch_store, repo=repo, token=(hf_token or None),
                        )
                        pulled = puller.pull_update_from_repo(
                            repo,
                            lane_obj.value,
                            int(round_index),
                            hk,
                            expected_weights_bytes=expected_bytes,
                        )
                        if pulled is not None and pulled.is_dir():
                            up_dir = pulled
                    except Exception as exc:  # noqa: BLE001
                        log.warning(
                            "publisher failed to pull update lane=%s r%s hk=%s from %s: %s",
                            lane_obj.value, round_index, hk[:12], repo, exc,
                        )
                        up_dir = None
            if up_dir is None:
                if allow_drop_missing:
                    log.warning(
                        "publisher dropping missing/deleted update lane=%s r%s hk=%s (F3)",
                        lane_obj.value, round_index, hk[:12],
                    )
                    dropped_missing.append(hk)
                    continue
                raise FileNotFoundError(f"failed to load agreed update for {hk}")
            try:
                upd = load_update(up_dir)
                if (upd.manifest.hotkey or "").strip() != hk:
                    raise ValueError(f"manifest hotkey mismatch for {hk}")
                if parent_digest and (upd.manifest.global_digest or "").strip().lower() != parent_digest:
                    raise ValueError(f"stale parent global_digest for {hk}")
                want_dig = want_digests.get(hk)
                if want_dig and tensors_digest(upd.tensors).lower() != want_dig:
                    raise ValueError(f"tensor digest mismatch for {hk}")
            except ValueError:
                if allow_drop_missing:
                    log.warning(
                        "publisher dropping invalid/tampered update lane=%s r%s hk=%s (F3)",
                        lane_obj.value, round_index, hk[:12],
                    )
                    dropped_missing.append(hk)
                    continue
                raise
            updates.append(upd)
            hotkeys.append(hk)

        if not updates:
            raise FileNotFoundError(
                f"no valid agreed updates available for {lane_obj.value} r{round_index} "
                f"(missing={dropped_missing})"
            )

        agg_out = Path(tmp) / "next"
        result = aggregate_updates(
            parent_state,
            updates,
            [],
            out=agg_out,
            allow_hotkeys=set(hotkeys),
            hotkeys=hotkeys,
            score_override=scores_map,
            round_scores=True,
        )
        if not result.used:
            raise ValueError("aggregate produced empty merge")
        if run_smoke:
            smoke_root = Path(tmp) / "smoke"
            materialize_serving_package(agg_out, smoke_root, lane=lane_obj)
            smoke_serving_package(smoke_root, items=2)

        next_round = int(result.next_global.round_index)
        next_digest = str(result.next_global.digest)
        store.put_global(lane_obj.value, next_round, agg_out)
        hf_uri = ""
        if hf is not None and hf.token:
            ref = hf.push_global(lane_obj.value, next_round, agg_out)
            hf_uri = ref.as_uri()
        store.prune_old_rounds(lane_obj.value)
        return {
            "next_round": next_round,
            "next_digest": next_digest,
            "hf_uri": hf_uri,
            "merge_digest": merge_digest,
            "proposers": proposers,
            "used": list(result.used),
            "dropped_missing": dropped_missing,
            "receipts": [r.to_dict() for r in agreeing],
        }
