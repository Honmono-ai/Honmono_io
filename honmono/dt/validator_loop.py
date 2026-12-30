"""Validator sync-phase loop: score updates, gauntlet payout, aggregate, gate publish."""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import torch

from honmono.chain.commitments import DtGlobalCommitment, DtMultiGlobalCommitment
from honmono.core.lanes import Lane
from honmono.dt.admission import (
    filter_duplicate_updates,
    filter_one_per_coldkey,
    filter_registered,
    tensors_digest,
)
from honmono.dt.aggregate import aggregate_updates
from honmono.dt.consensus import (
    MergeReceipt,
    build_receipt,
    decide_publish,
    receipt_merge_digest_valid,
    receipt_signature_ok,
    reconcile_inputs,
    sign_receipt,
)
from honmono.dt.constants import (
    DT_ACTIVE_VALIDATOR_LOOKBACK_WINDOWS,
    DT_CONSENSUS_FINALIZE_BLOCKS,
    DT_DOWNLOAD_WORKERS,
    DT_EVAL_SUBSAMPLE,
    DT_HOLDOUT_SECRET,
    DT_KEEP_ROUNDS,
    DT_MAX_TOP2_LAYER_ENERGY,
    DT_MERGE_QUORUM,
    DT_MIN_ACTIVE_PARAM_FRACTION,
    DT_MIN_DELTA_NORM,
    DT_MIN_QUORUM_STAKE_FRACTION,
    DT_MIN_TRAIN_STEPS,
    DT_PAID_TOP,
    DT_POWER,
    DT_REGRESSION_EPS,
    DT_REPLAY_LOOKBACK_ROUNDS,
    DT_REQUIRE_ALL_LANE_DATASETS,
    DT_REQUIRE_SYNC_SAMPLE,
    DT_SCORE_DECIMALS,
    DT_SYNC_SAMPLE_KEYS,
    GLOBAL_WEIGHTS,
    scoring_params_digest,
)
from honmono.dt.gauntlet import (
    PeerState,
    apply_slashes,
    gauntlet_payout,
    load_peers,
    poc_ratio,
    poc_weight,
    power_normalize,
    save_peers,
    sync_score,
)
from honmono.dt.regression import check_regression, holdout_metrics
from honmono.dt.score import (
    ContributionScore,
    evaluate_parent,
    evaluate_parent_slices,
    mean_bce_for_weights,
    score_update,
    score_update_loss_only,
    score_update_per_dataset,
)
from honmono.dt.state import GlobalState, load_global
from honmono.dt.store import FileStore
from honmono.dt.update import WeightUpdate, compute_update_digest, load_update
from honmono.dt.windows import (
    WindowConfig,
    sync_phase,
    update_end,
    window_index,
    window_start,
)

log = logging.getLogger("honmono.dt.validator_loop")


def _flag(raw: str | bool) -> bool:
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def _uid_for_hotkey(hotkey: str, uid_by_hotkey: dict[str, int] | None = None) -> int:
    if uid_by_hotkey:
        if hotkey in uid_by_hotkey:
            return int(uid_by_hotkey[hotkey])
        return -1
    digest = hashlib.sha256(hotkey.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % 10_000


def _sync_for_update(global_state: GlobalState, update: WeightUpdate) -> float:
    """Verify update parent digest against validator's θ (D8: empty digest fails)."""
    parent = (update.manifest.global_digest or "").strip()
    if not parent or parent != global_state.digest:
        return 0.25
    if _flag(DT_REQUIRE_SYNC_SAMPLE) and update.manifest.sync_sample:
        return sync_score(
            global_state.weights,
            update.manifest.sync_sample,
            sample_keys=DT_SYNC_SAMPLE_KEYS,
            seed=global_state.round_index,
        )
    return 1.0


def _poc_for_update(
    global_state: GlobalState,
    update: WeightUpdate,
    *,
    committing_hotkey: str,
    device: str,
    uid_by_hotkey: dict[str, int] | None = None,
    allow_synthetic: bool = False,
    parent_loss_cache: dict[tuple, float] | None = None,
    corpus_cache: dict[str, list] | None = None,
    shard_batch_cache: dict[tuple, list] | None = None,
    require_all_datasets: bool = False,
) -> float:
    """Loss-only PoC check on assigned vs secret random shard (per-dataset when mounted).

    Caches loaded corpus lists, decoded shard batches, and parent loss by
    ``(shard_id, ds_name)`` so scaling to 100+ miners never recomputes the same
    16 shards repeatedly.
    """
    from honmono.dt.data import poc_batches_by_dataset_for_uid, poc_batches_for_uid, poc_shards

    uid = _uid_for_hotkey(committing_hotkey, uid_by_hotkey)
    if uid < 0:
        return 0.0
    # Offline tests have no metagraph map; do not penalize PoC without UIDs.
    if not uid_by_hotkey:
        return 1.0
    cache = parent_loss_cache if parent_loss_cache is not None else {}
    assigned_id, random_id = poc_shards(
        uid, global_state.round_index, secret=DT_HOLDOUT_SECRET,
    )
    try:
        per_ds = poc_batches_by_dataset_for_uid(
            global_state.lane,
            uid=uid,
            round_index=global_state.round_index,
            corpus_cache=corpus_cache,
            shard_batch_cache=shard_batch_cache,
        )
        if len(per_ds) >= 2:
            passed = 0
            for ds_name, (a_batches, r_batches) in sorted(per_ds.items()):
                a_key = (assigned_id, ds_name)
                r_key = (random_id, ds_name)
                if a_key not in cache:
                    cache[a_key] = mean_bce_for_weights(
                        global_state, global_state.weights, a_batches, device=device,
                    )
                if r_key not in cache:
                    cache[r_key] = mean_bce_for_weights(
                        global_state, global_state.weights, r_batches, device=device,
                    )
                on_a = score_update_loss_only(
                    global_state, update, a_batches, device=device, parent_loss=cache[a_key],
                )
                on_r = score_update_loss_only(
                    global_state, update, r_batches, device=device, parent_loss=cache[r_key],
                )
                if poc_ratio(on_a, on_r) >= 0.5:
                    passed += 1
                elif require_all_datasets:
                    return 0.0
            return 1.0 if passed == len(per_ds) else 0.0

        assigned_batches, random_batches, _src = poc_batches_for_uid(
            global_state.lane,
            uid=uid,
            round_index=global_state.round_index,
            allow_synthetic=allow_synthetic,
            shard_batch_cache=shard_batch_cache,
        )
        a_key = (assigned_id, "__mixed__")
        r_key = (random_id, "__mixed__")
        if a_key not in cache:
            cache[a_key] = mean_bce_for_weights(
                global_state, global_state.weights, assigned_batches, device=device,
            )
        if r_key not in cache:
            cache[r_key] = mean_bce_for_weights(
                global_state, global_state.weights, random_batches, device=device,
            )
        on_assigned = score_update_loss_only(
            global_state, update, assigned_batches, device=device, parent_loss=cache[a_key],
        )
        on_random = score_update_loss_only(
            global_state, update, random_batches, device=device, parent_loss=cache[r_key],
        )
    except (ValueError, RuntimeError, KeyError, FileNotFoundError, OSError):
        return 0.0
    return poc_ratio(on_assigned, on_random)


def _collect_peer_receipts(
    store: FileStore,
    lane: str,
    round_index: int,
    *,
    window: int | None = None,
    expected_parent_digest: str = "",
    exclude_hotkey: str = "",
    require_signed: bool = False,
    validator_permits: set[str] | None = None,
) -> list[MergeReceipt]:
    # D12: Pull signed receipts from honmono-api first (no shared HF write token needed).
    try:
        from honmono.dt.report_api import pull_dt_receipts

        for item in pull_dt_receipts(lane, round_index, window=window):
            prop = str(item.get("proposer") or (item.get("receipt") or {}).get("proposer") or "")
            if prop:
                store.put_receipt(lane, round_index, prop, item)
    except Exception as exc:  # noqa: BLE001
        log.warning("pull_dt_receipts failed lane=%s r%s: %s", lane, round_index, exc)
    try:
        from honmono.dt.hf_store import maybe_hf_store

        hf = maybe_hf_store(store)
        if hf is not None:
            hf.pull_receipts(lane, round_index)
    except Exception as exc:  # noqa: BLE001
        log.warning("hf pull_receipts failed lane=%s r%s: %s", lane, round_index, exc)
    want_lane = str(lane).strip().lower()
    want_parent = str(expected_parent_digest or "").strip().lower()
    local_params = scoring_params_digest()
    out: list[MergeReceipt] = []
    for raw in store.list_receipts(lane, round_index):
        try:
            inner = raw.get("receipt") if isinstance(raw.get("receipt"), dict) else raw
            receipt = MergeReceipt.from_dict(inner)
        except Exception:  # noqa: BLE001
            continue
        # Strictly bind peer receipt to THIS lane, round, window, parent θ, and scoring params (F16/Issue 9).
        if receipt.lane.strip().lower() != want_lane:
            continue
        if int(receipt.round_index) != int(round_index):
            continue
        if window is not None and int(receipt.window) != int(window):
            continue
        if want_parent and receipt.parent_digest.strip().lower() != want_parent:
            continue
        if not receipt.params_digest.strip() or receipt.params_digest.strip().lower() != local_params:
            log.warning(
                "ignoring peer receipt from %s with missing/mismatched params_digest=%r (local=%s) (Issue 9)",
                receipt.proposer[:12],
                receipt.params_digest[:12],
                local_params[:12],
            )
            continue
        # Key permits & self-exclusion strictly on the signed receipt.proposer (not outer envelope).
        signed_proposer = receipt.proposer.strip()
        outer_proposer = str(raw.get("proposer") or "").strip() if isinstance(raw, dict) else ""
        if outer_proposer and signed_proposer and outer_proposer != signed_proposer:
            continue
        proposer = signed_proposer or outer_proposer
        if not proposer:
            continue
        if exclude_hotkey and proposer == exclude_hotkey:
            continue
        if validator_permits is not None and proposer not in validator_permits:
            continue
        if not receipt_merge_digest_valid(receipt):
            continue
        if require_signed:
            if not signed_proposer or not receipt.signature or not receipt_signature_ok(
                receipt, allow_dev=False, require=True,
            ):
                continue
        elif receipt.signature and not receipt_signature_ok(receipt, allow_dev=True, require=True):
            continue
        out.append(receipt)
    return out


def _remerge_agreed_updates(
    *,
    store: FileStore,
    lane: Lane,
    target_round: int,
    global_state: GlobalState,
    used_hotkeys: list[str],
    agreed_digests: dict[str, str],
    agreed_scores: dict[str, float],
    committed_repos: dict[str, str],
    sync_scores: dict[str, float],
    out_dir: Path,
):
    """Deterministically re-merge agreed top-K updates (G2/F4/L5).

    Returns ``(AggregateResult, complete)`` where ``complete`` is True only when
    every agreed hotkey was loaded, parent-checked, and digest-verified.
    """
    parent_weights_path = store.get_global(lane.value, target_round) / GLOBAL_WEIGHTS
    expected_upd_bytes = (
        parent_weights_path.stat().st_size if parent_weights_path.is_file() else None
    )
    re_updates: list[WeightUpdate] = []
    re_hotkeys: list[str] = []
    expected_hks = [hk for hk in sorted(set(used_hotkeys)) if float(sync_scores.get(hk, 1.0)) >= 0.5]
    for hk in expected_hks:
        up_path = store._update_dir(lane.value, target_round, hk)  # noqa: SLF001
        if not up_path.is_dir() and committed_repos.get(hk):
            with contextlib.suppress(Exception):
                from honmono.dt.hf_store import HfDtStore, maybe_hf_store

                hf_puller = maybe_hf_store(store) or HfDtStore(
                    store, repo=committed_repos[hk], token=None,
                )
                hf_puller.pull_update_from_repo(
                    committed_repos[hk],
                    lane.value,
                    target_round,
                    hk,
                    expected_weights_bytes=expected_upd_bytes,
                )
        if up_path.is_dir():
            try:
                upd = load_update(up_path)
                if (
                    upd.manifest.global_digest
                    and upd.manifest.global_digest.strip().lower()
                    != global_state.digest.lower()
                ):
                    continue
                want_dig = agreed_digests.get(hk)
                if want_dig and tensors_digest(upd.tensors).lower() != want_dig.lower():
                    continue
                re_updates.append(upd)
                re_hotkeys.append(hk)
            except Exception:  # noqa: BLE001
                continue
    re_res = aggregate_updates(
        global_state,
        re_updates,
        [],
        out=out_dir,
        allow_hotkeys=set(expected_hks),
        hotkeys=re_hotkeys,
        score_override=agreed_scores,
        round_scores=True,
    )
    complete = bool(expected_hks) and len(re_updates) == len(expected_hks) and bool(re_res.used)
    return re_res, complete


def _encode_global_announcement(
    store: FileStore,
    lane: Lane,
    round_index: int,
    digest: str,
    *,
    existing_globals: dict[str, tuple[int, str]] | None = None,
) -> str:
    """Encode multi-lane ``dg2`` pinning all known lanes without regressing rounds (V3)."""
    lanes: dict[str, tuple[int, str]] = dict(existing_globals or {})
    for other in Lane:
        if other == lane:
            continue
        try:
            g = load_global(store.get_global(other.value))
            prev = lanes.get(other.value)
            # Never regress a lane's round if local store already published ahead of chain lag.
            if prev is None or int(g.round_index) > int(prev[0]):
                lanes[other.value] = (int(g.round_index), g.digest)
        except Exception:  # noqa: BLE001
            continue
    lanes[lane.value] = (int(round_index), str(digest))
    if len(lanes) > 1:
        return DtMultiGlobalCommitment.for_lanes(lanes).encode()
    return DtGlobalCommitment.for_global(lane.value, int(round_index), str(digest)).encode()


def _apply_final_peers(
    peers_file: Path,
    *,
    active_scores: dict[str, float],
    sync_scores: dict[str, float],
    poc_scores: dict[str, float],
    malformed_registered: list[str],
    power: float,
    target_round: int,
    delivered_hotkeys: set[str] | None = None,
) -> tuple[dict[str, PeerState], dict[str, float]]:
    """Apply slashes and rating updates ONCE per finalized window (V6/F7).

    F7: Every valid on-time miner in ``delivered_hotkeys`` counts as active (never punished
    as absent just for ranking outside the top 10), and genuinely absent peers are charged
    exactly ONE missed window per finalized window.
    """
    peers: dict[str, PeerState] = load_peers(peers_file) if peers_file.is_file() else {}
    for hk in malformed_registered:
        peer = peers.get(hk) or PeerState(hotkey=hk)
        apply_slashes(peer, bad_sync=True)
        peers[hk] = peer
    active = set(active_scores) | set(delivered_hotkeys or ())
    for hk in active:
        peer = peers.get(hk) or PeerState(hotkey=hk)
        if float(sync_scores.get(hk, 1.0)) < 0.5:
            apply_slashes(peer, bad_sync=True)
        peer.last_active_round = int(target_round)
        peers[hk] = peer
    for hk, peer in list(peers.items()):
        if hk in active:
            continue
        # F7: Charge each missed window ONCE (0.75 participation, 0.95 mu per missed window).
        apply_slashes(peer, missed_put=False, inactive_windows=1)
    shares = gauntlet_payout(
        peers,
        active_scores,
        sync_scores=sync_scores,
        poc_scores=poc_scores,
        power=power,
        round_index=target_round,
        update_ratings=True,
    )
    save_peers(peers_file, peers)
    return peers, shares


def _preview_shares(
    peers_file: Path,
    *,
    active_scores: dict[str, float],
    sync_scores: dict[str, float],
    poc_scores: dict[str, float],
    malformed_registered: list[str],
    power: float,
    target_round: int,
    delivered_hotkeys: set[str] | None = None,
) -> dict[str, float]:
    """Compute payout shares on an in-memory copy of peers without mutating disk (V6/F7)."""
    peers: dict[str, PeerState] = load_peers(peers_file) if peers_file.is_file() else {}
    for hk in malformed_registered:
        peer = peers.get(hk) or PeerState(hotkey=hk)
        apply_slashes(peer, bad_sync=True)
        peers[hk] = peer
    active = set(active_scores) | set(delivered_hotkeys or ())
    for hk in active:
        peer = peers.get(hk) or PeerState(hotkey=hk)
        if float(sync_scores.get(hk, 1.0)) < 0.5:
            apply_slashes(peer, bad_sync=True)
        peer.last_active_round = int(target_round)
        peers[hk] = peer
    for hk, peer in list(peers.items()):
        if hk in active:
            continue
        apply_slashes(peer, missed_put=False, inactive_windows=1)
    return gauntlet_payout(
        peers,
        active_scores,
        sync_scores=sync_scores,
        poc_scores=poc_scores,
        power=power,
        round_index=target_round,
        update_ratings=True,
    )


def _missing_manifest_datasets(lane: Lane, update: WeightUpdate) -> list[str]:
    """Return required datasets for ``lane`` missing from the miner's manifest."""
    from honmono.dt.datasets.registry import required_datasets_for_lane

    required = required_datasets_for_lane(lane)
    if not required:
        return []
    declared = {
        str(d).strip().lower()
        for d in (update.manifest.datasets or ())
        if str(d).strip()
    }
    return [name for name in required if name.lower() not in declared]


def _undersized_manifest_datasets(lane: Lane, update: WeightUpdate) -> dict[str, tuple[int, int]]:
    """Return required datasets whose manifest sample count is below enforced minimum."""
    from honmono.dt.datasets.registry import min_samples_for_dataset, required_datasets_for_lane

    required = required_datasets_for_lane(lane)
    counts = {
        str(k).strip().lower(): int(v)
        for k, v in (update.manifest.dataset_counts or {}).items()
        if str(k).strip()
    }
    bad: dict[str, tuple[int, int]] = {}
    for name in required:
        min_req = min_samples_for_dataset(name)
        if min_req <= 1:
            continue
        got = counts.get(name.lower(), 0)
        if got < min_req:
            bad[name] = (got, min_req)
    return bad


def _check_update_capacity(
    global_state: GlobalState,
    update: WeightUpdate,
) -> tuple[bool, str, dict[str, float | int]]:
    """Pre-evaluation compute/capacity check on delta tensors & declared steps.

    Catches zero/no-op updates, frozen-backbone head-only training, and
    under-stepped low-capacity submissions BEFORE running any forward pass.
    """
    import math

    try:
        delta = update.as_delta(global_state)
    except Exception as exc:  # noqa: BLE001
        return False, f"invalid delta: {exc}", {}

    sq_parts: list[float] = []
    bn_sq_parts: list[float] = []
    layer_energies: list[float] = []
    trainable_tensors = 0
    active_tensors = 0
    for key in sorted(delta):
        if key.endswith("num_batches_tracked"):
            continue
        tensor = delta[key].detach().cpu().float()
        if not tensor.is_floating_point() or tensor.numel() == 0:
            continue
        norm_sq = float(tensor.double().pow(2).sum().item())
        if key.endswith(("running_mean", "running_var")):
            bn_sq_parts.append(norm_sq)
            if key.endswith("running_var"):
                cand_var = global_state.weights[key].detach().cpu().float() + tensor
                if bool((cand_var <= 1e-6).any().item()):
                    return False, f"unsafe BatchNorm running_var <= 1e-6 in {key}", {}
            continue
        trainable_tensors += 1
        sq_parts.append(norm_sq)
        layer_energies.append(norm_sq)
        if math.sqrt(max(0.0, norm_sq)) > 1e-7:
            active_tensors += 1

    total_energy = math.fsum(sq_parts)
    total_norm = math.sqrt(max(0.0, total_energy))
    bn_norm = math.sqrt(max(0.0, math.fsum(bn_sq_parts)))
    active_frac = (
        float(active_tensors) / float(trainable_tensors)
        if trainable_tensors > 0
        else 0.0
    )
    top2_share = (
        math.fsum(sorted(layer_energies, reverse=True)[:2]) / total_energy
        if (len(layer_energies) >= 4 and total_energy > 0.0)
        else 0.0
    )
    meta: dict[str, float | int] = {
        "delta_norm": round(total_norm, 6),
        "bn_delta_norm": round(bn_norm, 6),
        "active_param_fraction": round(active_frac, 4),
        "top2_layer_energy": round(top2_share, 4),
        "active_tensors": active_tensors,
        "trainable_tensors": trainable_tensors,
    }
    if total_norm < float(DT_MIN_DELTA_NORM):
        return (
            False,
            f"delta norm {total_norm:.2e} < min {DT_MIN_DELTA_NORM:.2e} (no-op / trivial update)",
            meta,
        )
    if active_frac < float(DT_MIN_ACTIVE_PARAM_FRACTION):
        return (
            False,
            (
                f"only {active_tensors}/{trainable_tensors} ({active_frac:.0%}) trainable layers "
                f"updated < min {DT_MIN_ACTIVE_PARAM_FRACTION:.0%} (frozen-backbone / low-capacity)"
            ),
            meta,
        )
    if len(layer_energies) >= 4 and top2_share > float(DT_MAX_TOP2_LAYER_ENERGY):
        return (
            False,
            (
                f"top-2 layers concentrate {top2_share:.0%} of update energy > max "
                f"{DT_MAX_TOP2_LAYER_ENERGY:.0%} (frozen-backbone / head-only + noise gaming)"
            ),
            meta,
        )
    if update.manifest.train_steps is not None and int(update.manifest.train_steps) < int(DT_MIN_TRAIN_STEPS):
        meta["train_steps"] = int(update.manifest.train_steps)
        return (
            False,
            f"train_steps {int(update.manifest.train_steps)} < min {DT_MIN_TRAIN_STEPS}",
            meta,
        )
    return True, "ok", meta


def run_validator_window(
    *,
    store: FileStore,
    lane: Lane,
    block: int,
    window_cfg: WindowConfig,
    peers_path: Path,
    holdout_batches,
    owner_hotkey: str = "owner",
    validator_hotkey: str = "validator",
    set_weights_callback: Callable[[dict[str, float]], None] | None = None,
    announce_callback: Callable[[str], None] | None = None,
    device: str = "cpu",
    regression_eps: float | None = None,
    power: float = DT_POWER,
    merge_quorum: int | None = None,
    uid_by_hotkey: dict[str, int] | None = None,
    coldkey_by_hotkey: dict[str, str] | None = None,
    signer: Any = None,
    commitments: list | None = None,
    put_deadline_block: int | None = None,
    defer_weights: bool = False,
    require_signed_receipts: bool = False,
    gate_batches=None,
    stake_by_hotkey: dict[str, float] | None = None,
    validator_permits: set[str] | None = None,
    preferred_round: int | None = None,
    preferred_digest: str | None = None,
    allow_synthetic_poc: bool | None = None,
    existing_globals: dict[str, tuple[int, str]] | None = None,
    holdout_slices: dict[str, list[tuple]] | None = None,
    require_all_datasets: bool | None = None,
) -> dict[str, Any]:
    """Aggregate only in score phase for the current window index."""
    del owner_hotkey  # reserved for dg2 signer identity on chain
    lane = Lane.parse(lane)
    from honmono.dt.determinism import pin_determinism

    pin_determinism()
    eps = DT_REGRESSION_EPS if regression_eps is None else float(regression_eps)
    quorum = DT_MERGE_QUORUM if merge_quorum is None else max(1, int(merge_quorum))
    proposer = str(validator_hotkey or "validator")
    uids = {str(k): int(v) for k, v in (uid_by_hotkey or {}).items()}
    coldkeys = {str(k): str(v or "") for k, v in (coldkey_by_hotkey or {}).items()}

    if not sync_phase(block, window_cfg):
        return {"status": "wait", "block": int(block), "reason": "not_sync_phase"}

    widx = window_index(block, window_cfg)
    prior = store.window_report(lane.value, widx)
    if prior:
        prior_pub = bool(prior.get("published"))
        return {
            "status": "wait",
            "block": int(block),
            "reason": "window_already_handled",
            "window": widx,
            "final_status": prior.get("status", "ok"),
            "published": prior_pub,
            "shares": prior.get("shares", {}) if prior_pub else {},
            "round": prior.get("round"),
        }

    try:
        from honmono.dt.sync_global import pull_latest_global

        # Issue 3: Respect window-locked (round, digest) so mid-window pins apply only next window.
        eff_pref_round = preferred_round
        eff_pref_digest = preferred_digest
        locked_win = store.get_window_global(lane.value, widx)
        if locked_win is not None and eff_pref_round is None:
            eff_pref_round, eff_pref_digest = locked_win
        synced = pull_latest_global(
            store, lane, preferred_round=eff_pref_round, preferred_digest=eff_pref_digest,
        )
        global_state = synced.state
        if locked_win is None:
            store.lock_window_global(
                lane.value, widx, round_index=global_state.round_index, digest=global_state.digest,
            )
    except FileNotFoundError:
        return {"status": "error", "reason": "missing_global"}

    pinned_arch = str((global_state.meta or {}).get("architecture") or "").strip()
    if pinned_arch:
        os.environ["HONMONO_DT_BACKBONE"] = pinned_arch

    round_index = int(global_state.round_index)
    target_round = round_index
    peers_file = Path(peers_path)
    window_end = window_start(widx, window_cfg) + window_cfg.window_blocks
    finalize_margin = min(
        DT_CONSENSUS_FINALIZE_BLOCKS, max(1, window_cfg.window_blocks // 4),
    )
    deadline_reached = int(block) >= (window_end - finalize_margin)
    total_validators = len(validator_permits) if validator_permits else None
    total_stake = (
        sum(max(0.0, float((stake_by_hotkey or {}).get(v, 0.0))) for v in validator_permits)
        if (validator_permits and stake_by_hotkey)
        else None
    )

    # Fast path (V6): if this window was already scored and is awaiting peer receipts,
    # do NOT re-score, re-slash, or re-update peer ratings. Only collect receipts & decide.
    pending = store.get_window_pending(lane.value, widx)
    if pending is not None and int(pending.get("round", -1)) == target_round:
        return _continue_pending_consensus(
            pending=pending,
            store=store,
            lane=lane,
            block=block,
            widx=widx,
            global_state=global_state,
            peers_file=peers_file,
            proposer=proposer,
            quorum=quorum,
            power=power,
            eps=eps,
            device=device,
            gate_batches=gate_batches if gate_batches is not None else holdout_batches,
            signer=signer,
            set_weights_callback=set_weights_callback,
            announce_callback=announce_callback,
            defer_weights=defer_weights,
            require_signed_receipts=require_signed_receipts,
            stake_by_hotkey=stake_by_hotkey,
            validator_permits=validator_permits,
            total_validators=total_validators,
            total_stake=total_stake,
            deadline_reached=deadline_reached,
            existing_globals=existing_globals,
        )

    # --- Phase A: Collect & verify committed updates (runs ONCE per window) ---
    # F11 + DoS protection: Resolve allowlist BEFORE downloading miner HF blobs or
    # running model evaluation so unapproved hotkeys cannot waste validator bandwidth/CPU.
    from honmono.dt.allowlist import resolve_allowlist

    allowlist = resolve_allowlist()
    allowlist_locked = allowlist.mode == "allow" and not allowlist.hotkeys
    allow_blocked: list[str] = []
    allow_blocked_seen: set[str] = set()

    def _mark_allow_blocked(hk: str) -> None:
        if hk not in allow_blocked_seen:
            allow_blocked_seen.add(hk)
            allow_blocked.append(hk)

    committed_entries: dict[str, Any] | None = None
    download_failed: list[str] = []
    digest_mismatch: list[str] = []
    try:
        from honmono.dt.hf_store import maybe_hf_store

        hf = maybe_hf_store(store)
        if commitments is not None:
            from honmono.chain.commitments import dt_updates
            from honmono.dt.hf_store import HfDtStore

            deadline = int(put_deadline_block if put_deadline_block is not None else block)
            put_start = update_end(widx, window_cfg)
            latest: dict[str, Any] = {}
            for hk, blk, dt_entry in dt_updates(commitments, deadline):
                if dt_entry.lane != lane.value or int(dt_entry.round_index) != int(target_round):
                    continue
                # Window-scoped commitments (V9): reject both wrong-window dt2 AND stale-window dt1.
                if int(blk) < int(put_start):
                    continue
                if dt_entry.window is not None and int(dt_entry.window) != int(widx):
                    continue
                if (
                    dt_entry.window is None
                    and require_signed_receipts
                    and not _flag(os.environ.get("HONMONO_DT_ALLOW_LEGACY_DT1", "0"))
                ):
                    continue
                if uid_by_hotkey is not None and hk not in uids:
                    continue
                latest[hk] = dt_entry
            committed_entries = {}
            parent_weights_path = store.get_global(lane.value, target_round) / GLOBAL_WEIGHTS
            expected_upd_bytes = (
                parent_weights_path.stat().st_size if parent_weights_path.is_file() else None
            )
            allowed_latest: list[tuple[str, Any]] = []
            for hk, dt_entry in sorted(latest.items()):
                if allowlist.active and not allowlist.permits(hk):
                    _mark_allow_blocked(hk)
                    continue
                allowed_latest.append((hk, dt_entry))

            # Pull committed updates from miner HF repos concurrently (scales to 100+ miners).
            to_fetch = [(hk, dt_entry) for hk, dt_entry in allowed_latest if dt_entry.repo]
            failed_downloads: set[str] = set()

            def _pull_one(hk_name: str, entry: Any) -> tuple[str, bool]:
                try:
                    puller = hf if hf is not None else HfDtStore(store, repo=entry.repo, token=None)
                    puller.pull_update_from_repo(
                        entry.repo,
                        lane.value,
                        target_round,
                        hk_name,
                        expected_weights_bytes=expected_upd_bytes,
                    )
                    return hk_name, True
                except Exception:  # noqa: BLE001
                    return hk_name, False

            if len(to_fetch) > 1 and int(DT_DOWNLOAD_WORKERS) > 1:
                workers = min(int(DT_DOWNLOAD_WORKERS), len(to_fetch))
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = [pool.submit(_pull_one, hk, entry) for hk, entry in to_fetch]
                    for fut in as_completed(futures):
                        hk_done, ok = fut.result()
                        if not ok:
                            failed_downloads.add(hk_done)
            else:
                for hk, entry in to_fetch:
                    hk_done, ok = _pull_one(hk, entry)
                    if not ok:
                        failed_downloads.add(hk_done)

            for hk, dt_entry in allowed_latest:
                if hk in failed_downloads:
                    download_failed.append(hk)
                    continue
                local = store._update_dir(lane.value, target_round, hk)  # noqa: SLF001
                if not Path(local).is_dir():
                    download_failed.append(hk)
                    continue
                # Recompute digest over weights + canonical manifest (V1); never trust miner digest file.
                try:
                    got = compute_update_digest(Path(local), require_manifest=True)
                except Exception:  # noqa: BLE001
                    digest_mismatch.append(hk)
                    continue
                if not dt_entry.matches_digest(got):
                    digest_mismatch.append(hk)
                    continue
                committed_entries[hk] = dt_entry
        elif hf is not None:
            hf.pull_updates(lane.value, target_round)
    except Exception:  # noqa: BLE001 - fall back to local cache only
        committed_entries = {} if commitments is not None else None

    # Pair every update path with its verified committing hotkey (V1).
    paired_paths: list[tuple[str, Path]] = []
    if committed_entries is not None:
        for hk in sorted(committed_entries):
            path = store._update_dir(lane.value, target_round, hk)  # noqa: SLF001
            if path.is_dir():
                paired_paths.append((hk, path))
    else:
        for path in store.list_updates(lane.value, target_round):
            paired_paths.append((path.name, path))

    loaded_pairs: list[tuple[str, WeightUpdate]] = []
    malformed: list[str] = []
    malformed_registered: list[str] = []
    unreg_blocked_pre: list[str] = []
    for commit_hk, path in paired_paths:
        if uid_by_hotkey is not None and commit_hk not in uids:
            unreg_blocked_pre.append(commit_hk)
            continue
        if allowlist.active and not allowlist.permits(commit_hk):
            _mark_allow_blocked(commit_hk)
            continue
        try:
            upd = load_update(path)
        except Exception:  # noqa: BLE001 — skip corrupt puts; do not slash untrusted names
            continue
        # V1: Refuse any update whose manifest names someone else, wrong lane, or wrong round.
        manifest_hk = (upd.manifest.hotkey or "").strip()
        if manifest_hk != commit_hk:
            malformed.append(commit_hk)
            if (not uids) or commit_hk in uids:
                malformed_registered.append(commit_hk)
            continue
        if upd.manifest.lane and upd.manifest.lane != lane.value:
            malformed.append(commit_hk)
            if (not uids) or commit_hk in uids:
                malformed_registered.append(commit_hk)
            continue
        if int(upd.manifest.round_index) != int(target_round):
            malformed.append(commit_hk)
            if (not uids) or commit_hk in uids:
                malformed_registered.append(commit_hk)
            continue
        loaded_pairs.append((commit_hk, upd))

    from honmono.dt.constants import DT_ALLOW_SYNTHETIC_HOLDOUT

    poc_allow_synth = (
        bool(allow_synthetic_poc)
        if allow_synthetic_poc is not None
        else _flag(DT_ALLOW_SYNTHETIC_HOLDOUT)
    )
    req_all_env = os.environ.get("HONMONO_DT_REQUIRE_ALL_LANE_DATASETS")
    req_all_cfg = _flag(req_all_env) if (req_all_env and req_all_env.strip()) else _flag(DT_REQUIRE_ALL_LANE_DATASETS)
    if require_all_datasets is not None:
        enforce_all_datasets = bool(require_all_datasets)
    elif holdout_slices and len(holdout_slices) >= 2:
        enforce_all_datasets = req_all_cfg
    elif require_signed_receipts and not poc_allow_synth:
        enforce_all_datasets = req_all_cfg
    else:
        enforce_all_datasets = False

    # Pre-evaluation anti-gaming gate: reject miners who did NOT train on all required
    # full-size datasets OR submitted low-capacity / frozen-backbone / trivial deltas
    # BEFORE running any model evaluation or PoC forward passes.
    incomplete_datasets: list[str] = []
    incomplete_missing: dict[str, list[str]] = {}
    undersized_datasets: list[str] = []
    undersized_detail: dict[str, dict[str, tuple[int, int]]] = {}
    low_capacity_blocked: list[str] = []
    low_capacity_reason: dict[str, str] = {}
    if enforce_all_datasets:
        eligible_pairs: list[tuple[str, WeightUpdate]] = []
        for commit_hk, upd in loaded_pairs:
            missing = _missing_manifest_datasets(lane, upd)
            if missing:
                incomplete_datasets.append(commit_hk)
                incomplete_missing[commit_hk] = missing
                log.info(
                    "skipping evaluation for %s lane=%s: missing required datasets %s",
                    commit_hk[:12],
                    lane.value,
                    missing,
                )
                continue
            undersized = _undersized_manifest_datasets(lane, upd)
            if undersized:
                undersized_datasets.append(commit_hk)
                undersized_detail[commit_hk] = undersized
                log.info(
                    "skipping evaluation for %s lane=%s: undersized datasets %s",
                    commit_hk[:12],
                    lane.value,
                    undersized,
                )
                continue
            cap_ok, cap_msg, _cap_meta = _check_update_capacity(global_state, upd)
            if not cap_ok:
                low_capacity_blocked.append(commit_hk)
                low_capacity_reason[commit_hk] = cap_msg
                log.info(
                    "skipping evaluation for %s lane=%s: low capacity (%s)",
                    commit_hk[:12],
                    lane.value,
                    cap_msg,
                )
                continue
            eligible_pairs.append((commit_hk, upd))
        loaded_pairs = eligible_pairs

    # Optional deterministic peer subsample AFTER zero-cost pre-evaluation gates (V8):
    # ensures incomplete/smoke/low-capacity spammers never waste subsample evaluation slots.
    if DT_EVAL_SUBSAMPLE > 0 and len(loaded_pairs) > DT_EVAL_SUBSAMPLE:
        import random as _random

        loaded_pairs = sorted(loaded_pairs, key=lambda pair: pair[0])
        rng = _random.Random(int(target_round) * 1_000_003 + int(widx))
        loaded_pairs = rng.sample(loaded_pairs, int(DT_EVAL_SUBSAMPLE))

    eval_t0 = time.monotonic()
    use_slice_scoring = bool(holdout_slices and len(holdout_slices) >= 2)
    # V8: Evaluate parent θ ONCE per window and reuse across every miner update.
    parent_metrics = (
        evaluate_parent(global_state, holdout_batches, device=device)
        if (loaded_pairs and not use_slice_scoring)
        else None
    )
    parent_slices = (
        evaluate_parent_slices(global_state, holdout_slices, device=device)
        if (loaded_pairs and use_slice_scoring and holdout_slices)
        else None
    )
    poc_parent_cache: dict[tuple, float] = {}
    poc_corpus_cache: dict[str, list] = {}
    poc_shard_batch_cache: dict[tuple, list] = {}
    poc_ran = 0
    poc_skipped_zero = 0

    scores: list[ContributionScore] = []
    score_map: dict[str, float] = {}
    sync_scores: dict[str, float] = {}
    poc_scores: dict[str, float] = {}
    scored_pairs: list[tuple[str, WeightUpdate]] = []
    available_digests: dict[str, str] = {}

    for commit_hk, update in loaded_pairs:
        available_digests[commit_hk] = tensors_digest(update.tensors)
        try:
            if use_slice_scoring and holdout_slices:
                scored = score_update_per_dataset(
                    global_state,
                    update,
                    holdout_slices,
                    device=device,
                    parent_slices=parent_slices,
                    hotkey_override=commit_hk,
                    require_all_slices=enforce_all_datasets,
                    strict_quality=enforce_all_datasets,
                )
            else:
                scored = score_update(
                    global_state,
                    update,
                    holdout_batches,
                    device=device,
                    parent_metrics=parent_metrics,
                    hotkey_override=commit_hk,
                    strict_quality=enforce_all_datasets,
                )
        except (ValueError, RuntimeError, KeyError, OSError):
            malformed.append(commit_hk)
            if (not uids) or commit_hk in uids:
                malformed_registered.append(commit_hk)
            continue
        scores.append(scored)
        scored_pairs.append((commit_hk, update))
        sync_scores[commit_hk] = _sync_for_update(global_state, update)
        if float(scored.score) <= 0.0:
            # Skip PoC forward passes for miners that already failed holdout (score <= 0).
            poc_skipped_zero += 1
            poc_scores[commit_hk] = 1.0
            score_map[commit_hk] = scored.score
        else:
            poc_ran += 1
            poc_val = _poc_for_update(
                global_state,
                update,
                committing_hotkey=commit_hk,
                device=device,
                uid_by_hotkey=uids,
                allow_synthetic=poc_allow_synth,
                parent_loss_cache=poc_parent_cache,
                corpus_cache=poc_corpus_cache,
                shard_batch_cache=poc_shard_batch_cache,
                require_all_datasets=enforce_all_datasets,
            )
            poc_scores[commit_hk] = poc_val
            # Fold PoC directly into score_map BEFORE consensus receipt & agreed_shares so
            # multi-validator signed_shares_map NEVER pays miners who failed Proof-of-Compute.
            if float(poc_val) < 0.5:
                score_map[commit_hk] = (
                    0.0 if enforce_all_datasets else float(scored.score) * poc_weight(poc_val)
                )
            else:
                score_map[commit_hk] = scored.score

    if scored_pairs:
        eval_elapsed = time.monotonic() - eval_t0
        log.info(
            "scored %d miners lane=%s r%d in %.2fs (poc_ran=%d poc_skipped_zero=%d cached_shards=%d)",
            len(scored_pairs),
            lane.value,
            target_round,
            eval_elapsed,
            poc_ran,
            poc_skipped_zero,
            len(poc_parent_cache),
        )

    registered, unreg_blocked = filter_registered(
        list(score_map), None if uid_by_hotkey is None else uids,
    )
    if unreg_blocked_pre:
        for hk in unreg_blocked_pre:
            if hk not in unreg_blocked:
                unreg_blocked.append(hk)
    if unreg_blocked:
        keep_reg = set(registered)
        for hk in unreg_blocked:
            score_map.pop(hk, None)
            sync_scores.pop(hk, None)
            poc_scores.pop(hk, None)
        scores = [s for s in scores if s.hotkey in keep_reg]
        scored_pairs = [(hk, u) for hk, u in scored_pairs if hk in keep_reg]

    # F11 defense-in-depth: also filter any remaining disallowed keys before copy/coldkey.
    score_map, allow_blocked_post = allowlist.filter_scores(score_map)
    for hk in allow_blocked_post:
        _mark_allow_blocked(hk)
    if allow_blocked_post:
        allow_blocked_set = set(allow_blocked_post)
        for hk in allow_blocked_post:
            sync_scores.pop(hk, None)
            poc_scores.pop(hk, None)
        scores = [s for s in scores if s.hotkey not in allow_blocked_set]
        scored_pairs = [(hk, u) for hk, u in scored_pairs if hk not in allow_blocked_set]

    # V9/F3: Anti-copy against current window, other miners' earlier stalled windows of the
    # same round (NEVER a miner's own stalled-round updates), and last round's winners.
    prior_entries_raw = store.get_prior_round_sketches_by_hotkey(
        lane.value, target_round, before_window=widx,
    )
    prior_entries = [
        (
            p_hk,
            p_dig,
            torch.tensor(p_vec, dtype=torch.float32) if p_vec else None,
        )
        for p_hk, p_dig, p_vec in prior_entries_raw
    ]
    prev_winners_raw = store.get_prev_round_winner_sketches(
        lane.value, target_round, lookback_rounds=DT_REPLAY_LOOKBACK_ROUNDS,
    )
    prev_winners = [
        (
            w_hk,
            w_dig,
            torch.tensor(w_vec, dtype=torch.float32) if w_vec else None,
        )
        for w_hk, w_dig, w_vec in prev_winners_raw
    ]
    # F4/V9: Synced updates always rank ahead of stale-parent updates during anti-copy so a
    # stale-parent submission can never evict an honest synced miner.
    dup_rank_scores = {
        hk: (float(sc) if float(sync_scores.get(hk, 1.0)) >= 0.5 else -1e6 + float(sc))
        for hk, sc in score_map.items()
    }
    kept_updates, copy_blocked, dup_meta = filter_duplicate_updates(
        [u for _, u in scored_pairs],
        score_by_hotkey=dup_rank_scores,
        hotkeys=[hk for hk, _ in scored_pairs],
        prior_entries=prior_entries,
        prev_round_winners=prev_winners,
    )
    copy_blocked_set = set(copy_blocked)
    if copy_blocked:
        for hk in copy_blocked:
            score_map.pop(hk, None)
            sync_scores.pop(hk, None)
            poc_scores.pop(hk, None)
        scores = [s for s in scores if s.hotkey not in copy_blocked_set]
        scored_pairs = [(hk, u) for hk, u in scored_pairs if hk not in copy_blocked_set]
    del kept_updates

    # F3: Save sketches WITH hotkey attribution so stalled rounds never block a miner's own work.
    if dup_meta.get("digests") or dup_meta.get("projections"):
        with contextlib.suppress(Exception):
            store.put_round_sketches(
                lane.value,
                target_round,
                widx,
                digests={str(k): str(v) for k, v in (dup_meta.get("digests") or {}).items()},
                projections={
                    str(k): v.detach().cpu().float().tolist()
                    for k, v in (dup_meta.get("projections") or {}).items()
                },
            )

    # Anti-Sybil: one paying hotkey per coldkey (best score wins).
    ranked_hk = sorted(score_map, key=lambda h: (-float(score_map[h]), h))
    kept_hk, sybil_blocked = filter_one_per_coldkey(
        ranked_hk, coldkey_by_hotkey=coldkeys,
    )
    if sybil_blocked:
        keep_set = set(kept_hk)
        for hk in sybil_blocked:
            score_map.pop(hk, None)
            sync_scores.pop(hk, None)
            poc_scores.pop(hk, None)
        scores = [s for s in scores if s.hotkey in keep_set]
        scored_pairs = [(hk, u) for hk, u in scored_pairs if hk in keep_set]

    blocked = (
        list(allow_blocked)
        + list(copy_blocked)
        + list(sybil_blocked)
        + list(malformed)
        + list(unreg_blocked)
        + list(incomplete_datasets)
        + list(undersized_datasets)
        + list(low_capacity_blocked)
    )
    # F7: Every valid, admitted, on-time miner counts as delivered (even outside top 10).
    delivered_hotkeys = sorted(score_map.keys())

    # Preview shares without mutating peers_path yet (V6: peers saved ONCE when window finalizes).
    # PoC was already folded into score_map above; pass neutral 1.0 here so we never double-penalize.
    neutral_poc = {hk: 1.0 for hk in poc_scores}
    preview_shares = _preview_shares(
        peers_file,
        active_scores=score_map,
        sync_scores=sync_scores,
        poc_scores=neutral_poc,
        malformed_registered=malformed_registered,
        power=power,
        target_round=target_round,
        delivered_hotkeys=set(delivered_hotkeys),
    )
    paid = {hk for hk, share in preview_shares.items() if float(share) > 0.0}

    gate = list(gate_batches) if gate_batches is not None else list(holdout_batches)
    parent_mcc, parent_accuracy = holdout_metrics(global_state, gate, device=device)

    scored_hotkeys = [hk for hk, _ in scored_pairs]
    scored_updates = [u for _, u in scored_pairs]
    update_digests = {hk: tensors_digest(u.tensors) for hk, u in scored_pairs}
    # F1: Only advertise updates that passed local admission filters in available_updates.
    available_digests = dict(update_digests)
    rounded_scores = {
        hk: round(float(val), int(DT_SCORE_DECIMALS)) for hk, val in score_map.items()
    }

    # F15: Per-miner outcome reasons so miners can always see why they were or weren't paid.
    miner_outcomes: dict[str, dict[str, Any]] = {}
    for hk in download_failed:
        miner_outcomes[hk] = {
            "status": "download_failed",
            "reason": "update file not downloadable",
        }
    for hk in digest_mismatch:
        miner_outcomes[hk] = {
            "status": "digest_mismatch",
            "reason": "update did not match on-chain commitment",
        }
    for hk in malformed:
        miner_outcomes[hk] = {
            "status": "malformed",
            "reason": "invalid weights or manifest",
        }
    for hk in unreg_blocked:
        miner_outcomes[hk] = {
            "status": "blocked_unregistered",
            "reason": "hotkey not on metagraph",
        }
    for hk in allow_blocked:
        miner_outcomes[hk] = {
            "status": "blocked_allowlist",
            "reason": "hotkey not on approved allowlist",
        }
    for hk in copy_blocked:
        miner_outcomes[hk] = {
            "status": "blocked_copy",
            "reason": "flagged as near-duplicate update",
        }
    for hk in sybil_blocked:
        miner_outcomes[hk] = {
            "status": "blocked_coldkey",
            "reason": "another hotkey of same coldkey scored higher",
        }
    for hk in incomplete_datasets:
        miss = incomplete_missing.get(hk, [])
        miner_outcomes[hk] = {
            "status": "blocked_incomplete_datasets",
            "missing_datasets": miss,
            "reason": (
                f"did not train on all required lane datasets ({', '.join(miss)}); "
                "model not evaluated"
            ),
        }
    for hk in undersized_datasets:
        detail = undersized_detail.get(hk, {})
        miner_outcomes[hk] = {
            "status": "blocked_undersized_datasets",
            "undersized_datasets": {
                k: {"loaded": v[0], "min_required": v[1]} for k, v in detail.items()
            },
            "reason": (
                "dataset sample counts below required full-dataset minimum "
                f"({', '.join(f'{k}:{v[0]}<{v[1]}' for k, v in sorted(detail.items()))}); "
                "model not evaluated"
            ),
        }
    for hk in low_capacity_blocked:
        miner_outcomes[hk] = {
            "status": "blocked_low_capacity",
            "reason": f"{low_capacity_reason.get(hk, 'insufficient training capacity')}; model not evaluated",
        }
    for hk, sc in score_map.items():
        rounded_sc = round(float(sc), int(DT_SCORE_DECIMALS))
        if hk in paid:
            miner_outcomes[hk] = {
                "status": "paid",
                "score": rounded_sc,
                "reason": "top-K positive contributor",
            }
        elif float(sc) <= 0.0:
            failed_poc = float(poc_scores.get(hk, 1.0)) < 0.5
            miner_outcomes[hk] = {
                "status": "failed_poc" if failed_poc else "non_positive_score",
                "score": rounded_sc,
                "reason": (
                    "failed Proof-of-Compute (assigned vs random shard check)"
                    if failed_poc
                    else "did not improve holdout"
                ),
            }
        else:
            miner_outcomes[hk] = {
                "status": "outside_top_k",
                "score": rounded_sc,
                "reason": "valid on-time update outside paid top-K",
            }

    with tempfile.TemporaryDirectory(prefix="honmono-dt-val-") as tmp:
        agg_out = Path(tmp) / "next"
        skip_merge = allowlist_locked or not paid
        if skip_merge:
            result = aggregate_updates(
                global_state, [], [], out=agg_out, allow_hotkeys=set(),
            )
        else:
            result = aggregate_updates(
                global_state,
                scored_updates,
                scores,
                out=agg_out,
                allow_hotkeys=paid,
                hotkeys=scored_hotkeys,
                score_override=rounded_scores,
                round_scores=True,
            )
        candidate: GlobalState = result.next_global
        next_mcc, next_accuracy = holdout_metrics(candidate, gate, device=device)
        ok_to_publish = (not skip_merge) and bool(result.used) and check_regression(
            parent_mcc, next_mcc, eps,
        )

        report: dict[str, Any] = {
            "lane": lane.value,
            "round": target_round,
            "window": widx,
            "parent_digest": global_state.digest,
            "parent_mcc": parent_mcc,
            "next_mcc": next_mcc,
            "parent_accuracy": parent_accuracy,
            "next_accuracy": next_accuracy,
            "paid_top": sorted(paid),
            "scores": [
                {
                    "hotkey": s.hotkey,
                    "uid": uids.get(s.hotkey),
                    "score": s.score,
                    "loss_before": s.loss_before,
                    "loss_after": s.loss_after,
                    "allowed": allowlist.permits(s.hotkey),
                }
                for s in scores
            ],
            "used": list(result.used),
            "dropped": list(result.dropped),
            "shares": preview_shares,
            "uids": {
                hk: uids[hk]
                for hk in set(score_map) | set(preview_shares) | set(blocked)
                if hk in uids
            },
            "published": False,
            "allowlist": allowlist.to_dict(),
            "blocked": blocked,
            "copy_blocked": list(copy_blocked),
            "sybil_blocked": list(sybil_blocked),
            "malformed": list(malformed),
            "incomplete_datasets": list(incomplete_datasets),
            "undersized_datasets": list(undersized_datasets),
            "low_capacity_blocked": list(low_capacity_blocked),
            "download_failed": list(download_failed),
            "digest_mismatch": list(digest_mismatch),
            "miner_outcomes": miner_outcomes,
            "architecture": str(
                (global_state.meta or {}).get("architecture")
                or os.environ.get("HONMONO_DT_BACKBONE")
                or "starter"
            ),
        }

        if not ok_to_publish:
            # Final non-publish outcome (regression or no positive paid updates).
            _, final_shares = _apply_final_peers(
                peers_file,
                active_scores=score_map,
                sync_scores=sync_scores,
                poc_scores=poc_scores,
                malformed_registered=malformed_registered,
                power=power,
                target_round=target_round,
                delivered_hotkeys=set(delivered_hotkeys),
            )
            dg1 = _encode_global_announcement(
                store, lane, round_index, global_state.digest,
                existing_globals=existing_globals,
            )
            report["published"] = False
            report["rejected"] = "regression" if (not skip_merge and result.used) else "no_updates"
            report["next_digest"] = global_state.digest
            report["shares"] = final_shares
            store.put_aggregate(lane.value, target_round, report)
            store.mark_window(
                lane.value,
                widx,
                {"published": False, "shares": {}, "round": target_round, "status": "ok"},
            )
            out = _build_window_output(
                report=report,
                status="ok",
                block=block,
                widx=widx,
                target_round=target_round,
                parent_digest=global_state.digest,
                next_digest=global_state.digest,
                next_round=round_index,
                parent_mcc=parent_mcc,
                published=False,
                rejected=True,
                shares=final_shares,
                score_map=score_map,
                dg1=dg1,
                used=list(result.used),
                n_updates=len(scored_updates),
                quorum=quorum,
                lane=lane,
            )
            return out

        committed_repos = {
            hk: str(entry.repo)
            for hk, entry in (committed_entries or {}).items()
            if getattr(entry, "repo", "")
        }
        # Build & persist input-agreement receipt (V2) with deterministic signed shares (Issue 9).
        initial_shares = {
            hk: round(float(sh), 6)
            for hk, sh in power_normalize(
                {hk: float(rounded_scores.get(hk, 0.0)) for hk in result.used},
                power=power,
            ).items()
            if float(sh) > 0.0
        }
        receipt = build_receipt(
            lane=lane.value,
            round_index=target_round,
            parent_digest=global_state.digest,
            next_digest=candidate.digest,
            used=result.used,
            update_digests=update_digests,
            scores=rounded_scores,
            window=widx,
            available_updates=available_digests,
            update_repos=committed_repos,
            shares=initial_shares,
        )
        if signer is not None:
            receipt = sign_receipt(receipt, signer)
        else:
            receipt = MergeReceipt(
                lane=receipt.lane,
                round_index=receipt.round_index,
                parent_digest=receipt.parent_digest,
                next_digest=receipt.next_digest,
                used=receipt.used,
                update_digests=receipt.update_digests,
                scores=receipt.scores,
                merge_digest=receipt.merge_digest,
                proposer=proposer,
                signature="",
                window=receipt.window,
                available_updates=receipt.available_updates,
                raw_scores=receipt.raw_scores,
                update_repos=receipt.update_repos,
                params_digest=receipt.params_digest,
                shares=receipt.shares,
            )

        store.put_pending_global(lane.value, candidate.round_index, agg_out)
        pending_payload: dict[str, Any] = {
            "round": target_round,
            "window": widx,
            "next_round": candidate.round_index,
            "next_digest": candidate.digest,
            "parent_digest": global_state.digest,
            "parent_mcc": parent_mcc,
            "next_mcc": next_mcc,
            "score_map": score_map,
            "rounded_scores": rounded_scores,
            "sync_scores": sync_scores,
            "poc_scores": poc_scores,
            "malformed_registered": malformed_registered,
            "scored_hotkeys": scored_hotkeys,
            "delivered_hotkeys": delivered_hotkeys,
            "uids": uids if uid_by_hotkey is not None else None,
            "coldkeys": coldkeys,
            "update_digests": update_digests,
            "available_digests": available_digests,
            "committed_repos": committed_repos,
            "receipt": receipt.to_dict(),
            "report": report,
            "n_updates": len(scored_updates),
            "allowlist_locked": allowlist_locked,
            "enforce_all_datasets": enforce_all_datasets,
            "paid": sorted(paid),
        }
        store.put_window_pending(lane.value, widx, pending_payload)

    return _continue_pending_consensus(
        pending=pending_payload,
        store=store,
        lane=lane,
        block=block,
        widx=widx,
        global_state=global_state,
        peers_file=peers_file,
        proposer=proposer,
        quorum=quorum,
        power=power,
        eps=eps,
        device=device,
        gate_batches=gate,
        signer=signer,
        set_weights_callback=set_weights_callback,
        announce_callback=announce_callback,
        defer_weights=defer_weights,
        require_signed_receipts=require_signed_receipts,
        stake_by_hotkey=stake_by_hotkey,
        validator_permits=validator_permits,
        total_validators=total_validators,
        total_stake=total_stake,
        deadline_reached=deadline_reached,
        existing_globals=existing_globals,
    )


def _continue_pending_consensus(
    *,
    pending: dict[str, Any],
    store: FileStore,
    lane: Lane,
    block: int,
    widx: int,
    global_state: GlobalState,
    peers_file: Path,
    proposer: str,
    quorum: int,
    power: float,
    eps: float,
    device: str,
    gate_batches,
    signer: Any,
    set_weights_callback: Callable[[dict[str, float]], None] | None,
    announce_callback: Callable[[str], None] | None,
    defer_weights: bool,
    require_signed_receipts: bool,
    stake_by_hotkey: dict[str, float] | None,
    validator_permits: set[str] | None,
    total_validators: int | None,
    total_stake: float | None,
    deadline_reached: bool,
    existing_globals: dict[str, tuple[int, str]] | None,
) -> dict[str, Any]:
    """Collect peer receipts, reconcile agreed inputs, and finalize when consensus completes (V2/V6)."""
    target_round = int(pending["round"])
    next_round = int(pending["next_round"])
    next_digest = str(pending["next_digest"])
    parent_mcc = float(pending["parent_mcc"])
    score_map: dict[str, float] = {str(k): float(v) for k, v in (pending.get("score_map") or {}).items()}
    sync_scores: dict[str, float] = {str(k): float(v) for k, v in (pending.get("sync_scores") or {}).items()}
    poc_scores: dict[str, float] = {str(k): float(v) for k, v in (pending.get("poc_scores") or {}).items()}
    malformed_registered: list[str] = list(pending.get("malformed_registered") or [])
    report: dict[str, Any] = dict(pending.get("report") or {})
    receipt = MergeReceipt.from_dict(pending["receipt"])

    report["merge_digest"] = receipt.merge_digest
    report["receipt"] = receipt.to_dict()
    report["proposer"] = proposer
    report["next_digest"] = next_digest
    report["next_round"] = next_round

    if require_signed_receipts and not receipt.signature:
        report["published"] = False
        report["rejected"] = "missing_signer"
        report["consensus"] = "await"
        report["awaiting_consensus"] = True
        return _build_window_output(
            report=report,
            status="awaiting_consensus",
            block=block,
            widx=widx,
            target_round=target_round,
            parent_digest=global_state.digest,
            next_digest=global_state.digest,
            next_round=target_round,
            parent_mcc=parent_mcc,
            published=False,
            rejected=False,
            shares=report.get("shares") or {},
            score_map=score_map,
            dg1="",
            used=list(receipt.used),
            n_updates=int(pending.get("n_updates") or 0),
            quorum=quorum,
            lane=lane,
            push_telemetry=False,
        )

    receipt_envelope = {"proposer": proposer, "receipt": receipt.to_dict()}
    store.put_receipt(lane.value, target_round, proposer, receipt_envelope)
    # D12 + Option 1 dedup: key on BOTH merge_digest and next_digest so Phase 2 updates always push.
    receipt_push_key = f"{receipt.merge_digest}:{receipt.next_digest}"
    last_pushed = str(pending.get("last_pushed_merge_digest") or "")
    if last_pushed != receipt_push_key:
        pushed_any = False
        try:
            from honmono.dt.report_api import push_dt_receipt

            if push_dt_receipt(lane.value, target_round, widx, proposer, receipt_envelope):
                pushed_any = True
        except Exception as exc:  # noqa: BLE001
            log.warning("push_dt_receipt failed lane=%s r%s: %s", lane.value, target_round, exc)
        try:
            from honmono.dt.hf_store import maybe_hf_store

            hf = maybe_hf_store(store)
            if hf is not None and hf.token:
                hf.push_receipt(lane.value, target_round, proposer, receipt_envelope)
                pushed_any = True
        except Exception as exc:  # noqa: BLE001
            report["hf_receipt_error"] = str(exc)
            log.warning("hf push_receipt failed lane=%s r%s: %s", lane.value, target_round, exc)
        if pushed_any:
            pending["last_pushed_merge_digest"] = receipt_push_key
            store.put_window_pending(lane.value, widx, pending)

    peer_receipts = _collect_peer_receipts(
        store,
        lane.value,
        target_round,
        window=widx,
        expected_parent_digest=global_state.digest,
        exclude_hotkey=proposer,
        require_signed=require_signed_receipts,
        validator_permits=validator_permits,
    )

    # F3: Count toward quorum ONLY permit-holding validators active in the last few windows,
    # while enforcing an absolute floor of total permit stake so tiny cabals cannot publish alone.
    reporting_now = [proposer] + [r.proposer for r in peer_receipts if r.proposer]
    with contextlib.suppress(Exception):
        store.record_reporting_validators(lane.value, widx, reporting_now)
    recent_reporting = store.active_reporting_validators(
        lane.value, current_window=widx, lookback=DT_ACTIVE_VALIDATOR_LOOKBACK_WINDOWS,
    )
    active_set = set(recent_reporting) | set(reporting_now)
    if validator_permits:
        active_set &= set(validator_permits)
    eff_total_validators = (
        max(quorum, len(active_set))
        if (active_set and len(recent_reporting) >= quorum)
        else total_validators
    )
    eff_total_stake = (
        sum(max(0.0, float((stake_by_hotkey or {}).get(v, 0.0))) for v in active_set)
        if (active_set and stake_by_hotkey)
        else total_stake
    )
    min_stake_floor = (
        float(total_stake) * float(DT_MIN_QUORUM_STAKE_FRACTION)
        if (total_stake is not None and float(total_stake) > 0.0)
        else None
    )
    reporting_stake_share = (
        (float(eff_total_stake) / float(total_stake))
        if (eff_total_stake is not None and total_stake is not None and float(total_stake) > 0.0)
        else None
    )
    report["reporting_stake_share"] = reporting_stake_share
    report["active_validators"] = len(active_set)
    # F8: Explicitly record counted and missing known validators, and warn loudly if any vote is absent.
    counted_validators = sorted(set(reporting_now))
    missing_validators = sorted(active_set - set(reporting_now))
    report["counted_validators"] = counted_validators
    report["missing_validators"] = missing_validators
    if missing_validators and deadline_reached:
        log.warning(
            "lane=%s w=%s missing votes from %d active validator(s) at vote close: %s (F8)",
            lane.value,
            widx,
            len(missing_validators),
            [v[:12] for v in missing_validators],
        )
    if (
        reporting_stake_share is not None
        and reporting_stake_share < float(DT_MIN_QUORUM_STAKE_FRACTION)
    ):
        log.warning(
            "lane=%s w=%s low reporting stake share=%.1f%% < floor=%.1f%%",
            lane.value,
            widx,
            reporting_stake_share * 100.0,
            float(DT_MIN_QUORUM_STAKE_FRACTION) * 100.0,
        )

    # F12: When more active validators exist than the minimum quorum, wait until either all
    # active validators report OR the fixed vote-close block (deadline_reached) before deciding.
    wait_for_close = bool(
        eff_total_validators is not None and int(eff_total_validators) > int(quorum)
    )

    # V2: Input reconciliation — if peers saw slightly different update sets or rounded scores,
    # check if a stake-majority agreed input set exists and reconcile before deciding!
    consensus_status = decide_publish(
        receipt,
        peer_receipts,
        quorum=quorum,
        stake_by_hotkey=stake_by_hotkey,
        total_validators=eff_total_validators,
        total_stake=eff_total_stake,
        min_stake=min_stake_floor,
        deadline_reached=deadline_reached,
        wait_for_close=wait_for_close,
    )
    reconciled_scores: dict[str, float] | None = (
        {str(k): float(v) for k, v in pending["reconciled_scores"].items()}
        if isinstance(pending.get("reconciled_scores"), dict)
        else None
    )
    reconciled_used: list[str] | None = (
        [str(x) for x in pending["reconciled_used"]]
        if isinstance(pending.get("reconciled_used"), list)
        else None
    )
    agreed_digests_map: dict[str, str] = (
        {str(k): str(v) for k, v in pending["agreed_digests"].items()}
        if isinstance(pending.get("agreed_digests"), dict)
        else {}
    )
    if consensus_status != "publish" and peer_receipts:
        reconciled = reconcile_inputs(
            receipt, peer_receipts, quorum=quorum, stake_by_hotkey=stake_by_hotkey,
        )
        if reconciled is not None:
            agreed_digests, agreed_scores = reconciled
            # F1: Re-run ALL admission filters (registration, allowlist, copy, coldkey) on
            # reconciled inputs BEFORE building agreed_receipt, paying, or merging so no
            # minority/misconfigured validator can force a blocked, copy, or Sybil miner in.
            pending_uids = pending.get("uids")
            if isinstance(pending_uids, dict):
                reg_ok, _ = filter_registered(list(agreed_scores), pending_uids)
                reg_set = set(reg_ok)
                agreed_scores = {hk: sc for hk, sc in agreed_scores.items() if hk in reg_set}
            from honmono.dt.allowlist import resolve_allowlist

            al_rec = resolve_allowlist()
            if al_rec.mode == "allow" and not al_rec.hotkeys:
                agreed_scores = {}
            else:
                agreed_scores, _ = al_rec.filter_scores(agreed_scores)

            # Re-run anti-copy on reconciled updates (skipping each miner's own stalled-round entries).
            merged_repos: dict[str, str] = dict(pending.get("committed_repos") or {})
            for pr in peer_receipts:
                for hk_r, repo_r in pr.update_repos:
                    if repo_r and hk_r not in merged_repos:
                        merged_repos[hk_r] = repo_r
            if agreed_scores:
                rec_enforce_all = bool(pending.get("enforce_all_datasets", False))
                rec_loaded_hks: list[str] = []
                rec_loaded_upds: list[WeightUpdate] = []
                for hk in sorted(agreed_scores):
                    up_path = store._update_dir(lane.value, target_round, hk)  # noqa: SLF001
                    if up_path.is_dir():
                        try:
                            rec_upd = load_update(up_path)
                        except Exception:  # noqa: BLE001
                            continue
                        if rec_enforce_all:
                            if (
                                _missing_manifest_datasets(lane, rec_upd)
                                or _undersized_manifest_datasets(lane, rec_upd)
                                or not _check_update_capacity(global_state, rec_upd)[0]
                            ):
                                agreed_scores.pop(hk, None)
                                continue
                        rec_loaded_upds.append(rec_upd)
                        rec_loaded_hks.append(hk)
                if rec_loaded_upds:
                    prior_raw = store.get_prior_round_sketches_by_hotkey(
                        lane.value, target_round, before_window=widx,
                    )
                    prior_ent = [
                        (p_hk, p_dig, torch.tensor(p_vec, dtype=torch.float32) if p_vec else None)
                        for p_hk, p_dig, p_vec in prior_raw
                    ]
                    prev_w_raw = store.get_prev_round_winner_sketches(
                        lane.value, target_round, lookback_rounds=DT_REPLAY_LOOKBACK_ROUNDS,
                    )
                    prev_w_ent = [
                        (w_hk, w_dig, torch.tensor(w_vec, dtype=torch.float32) if w_vec else None)
                        for w_hk, w_dig, w_vec in prev_w_raw
                    ]
                    _, rec_copy_blocked, _ = filter_duplicate_updates(
                        rec_loaded_upds,
                        score_by_hotkey=agreed_scores,
                        hotkeys=rec_loaded_hks,
                        prior_entries=prior_ent,
                        prev_round_winners=prev_w_ent,
                    )
                    for hk in rec_copy_blocked:
                        agreed_scores.pop(hk, None)

            # Re-run anti-Sybil (one paying hotkey per coldkey, best agreed score wins).
            pending_coldkeys = pending.get("coldkeys")
            if isinstance(pending_coldkeys, dict) and pending_coldkeys and agreed_scores:
                rec_ranked = sorted(agreed_scores, key=lambda h: (-float(agreed_scores[h]), h))
                rec_kept_ck, _ = filter_one_per_coldkey(
                    rec_ranked, coldkey_by_hotkey=pending_coldkeys,
                )
                ck_set = set(rec_kept_ck)
                agreed_scores = {hk: sc for hk, sc in agreed_scores.items() if hk in ck_set}

            agreed_digests = {hk: d for hk, d in agreed_digests.items() if hk in agreed_scores}
            agreed_digests_map = dict(agreed_digests)
            # F4: Apply deterministic sync check (>= 0.5) and top-K cap BEFORE receipt & merge
            # so stale-parent updates never enter the merge and one top-10 governs merge + pay.
            agreed_synced = {
                hk: sc
                for hk, sc in agreed_scores.items()
                if float(sc) > 0.0 and float(sync_scores.get(hk, 1.0)) >= 0.5
            }
            top_hks = sorted(
                agreed_synced, key=lambda h: (-float(agreed_synced[h]), h),
            )[: max(1, int(DT_PAID_TOP))]
            agreed_positive = {hk: agreed_synced[hk] for hk in top_hks}
            if agreed_positive:
                # L4 + Option 1: Preserve immutable raw_scores and merged update_repos metadata.
                raw_sc_map = dict(receipt.raw_scores or receipt.scores)
                # G2: Deterministically re-merge the agreed inputs BEFORE signing agreed_receipt
                # so receipt.next_digest (covered by the whole-receipt signature) binds to the
                # exact θ digest the Option 1 publisher produces, never the stale first-pass merge.
                agreed_next_digest = ""
                remerge_complete_p2 = False
                remerged_used_p2: list[str] = []
                with tempfile.TemporaryDirectory(prefix="honmono-dt-rec-") as rec_tmp:
                    rec_out = Path(rec_tmp) / "agreed_next"
                    rec_res, remerge_complete_p2 = _remerge_agreed_updates(
                        store=store,
                        lane=lane,
                        target_round=target_round,
                        global_state=global_state,
                        used_hotkeys=sorted(agreed_positive),
                        agreed_digests=agreed_digests_map,
                        agreed_scores=agreed_positive,
                        committed_repos=merged_repos,
                        sync_scores=sync_scores,
                        out_dir=rec_out,
                    )
                    if remerge_complete_p2 and rec_res.used:
                        agreed_next_digest = rec_res.next_global.digest
                        remerged_used_p2 = list(rec_res.used)
                        store.put_pending_global(lane.value, rec_res.next_global.round_index, rec_out)
                        next_digest = agreed_next_digest
                        next_round = rec_res.next_global.round_index
                        pending["next_digest"] = agreed_next_digest
                        pending["next_round"] = next_round
                        pending["remerge_complete"] = True
                        pending["remerged_used"] = remerged_used_p2
                    else:
                        pending["remerge_complete"] = False
                        pending["remerged_used"] = []

                # Issue 9: Compute deterministic final payout shares from consensus-agreed scores
                # and sign them inside agreed_receipt so all agreeing validators pay identically.
                agreed_shares = {
                    hk: round(float(sh), 6)
                    for hk, sh in power_normalize(agreed_positive, power=power).items()
                    if float(sh) > 0.0
                }
                agreed_receipt = build_receipt(
                    lane=lane.value,
                    round_index=target_round,
                    parent_digest=global_state.digest,
                    next_digest=agreed_next_digest,
                    used=sorted(agreed_positive),
                    update_digests=agreed_digests,
                    scores=agreed_positive,
                    window=widx,
                    available_updates=agreed_digests,
                    raw_scores=raw_sc_map,
                    update_repos=merged_repos,
                    shares=agreed_shares,
                )
                receipt_changed = (
                    agreed_receipt.merge_digest != receipt.merge_digest
                    or (bool(agreed_next_digest) and agreed_receipt.next_digest != receipt.next_digest)
                )
                if receipt_changed:
                    if signer is not None:
                        agreed_receipt = sign_receipt(agreed_receipt, signer)
                    else:
                        agreed_receipt = MergeReceipt(
                            lane=agreed_receipt.lane,
                            round_index=agreed_receipt.round_index,
                            parent_digest=agreed_receipt.parent_digest,
                            next_digest=agreed_receipt.next_digest,
                            used=agreed_receipt.used,
                            update_digests=agreed_receipt.update_digests,
                            scores=agreed_receipt.scores,
                            merge_digest=agreed_receipt.merge_digest,
                            proposer=proposer,
                            signature="",
                            window=agreed_receipt.window,
                            available_updates=agreed_receipt.available_updates,
                            raw_scores=agreed_receipt.raw_scores,
                            update_repos=agreed_receipt.update_repos,
                            params_digest=agreed_receipt.params_digest,
                            shares=agreed_receipt.shares,
                        )
                    reconciled_scores = agreed_positive
                    reconciled_used = sorted(agreed_positive)
                    receipt = agreed_receipt
                    pending["receipt"] = receipt.to_dict()
                    pending["reconciled_scores"] = reconciled_scores
                    pending["reconciled_used"] = reconciled_used
                    pending["agreed_shares"] = agreed_shares
                    pending["agreed_digests"] = agreed_digests_map
                    pending["committed_repos"] = merged_repos
                    reconciled_env = {"proposer": proposer, "receipt": receipt.to_dict()}
                    store.put_receipt(lane.value, target_round, proposer, reconciled_env)
                    pushed_rec = False
                    try:
                        from honmono.dt.report_api import push_dt_receipt

                        if push_dt_receipt(lane.value, target_round, widx, proposer, reconciled_env):
                            pushed_rec = True
                    except Exception as exc:  # noqa: BLE001
                        log.warning("push_dt_receipt (reconciled) failed: %s", exc)
                    try:
                        from honmono.dt.hf_store import maybe_hf_store

                        hf = maybe_hf_store(store)
                        if hf is not None and hf.token:
                            hf.push_receipt(lane.value, target_round, proposer, reconciled_env)
                            pushed_rec = True
                    except Exception as exc:  # noqa: BLE001
                        log.warning("hf push_receipt (reconciled) failed: %s", exc)
                    if pushed_rec:
                        pending["last_pushed_merge_digest"] = (
                            f"{receipt.merge_digest}:{receipt.next_digest}"
                        )
                    store.put_window_pending(lane.value, widx, pending)
                    consensus_status = decide_publish(
                        receipt,
                        peer_receipts,
                        quorum=quorum,
                        stake_by_hotkey=stake_by_hotkey,
                        total_validators=eff_total_validators,
                        total_stake=eff_total_stake,
                        min_stake=min_stake_floor,
                        deadline_reached=deadline_reached,
                        wait_for_close=wait_for_close,
                    )
                # L4: A valid reconciled input exists; wait before deadline for peers to match it.
                if consensus_status != "publish" and not deadline_reached:
                    consensus_status = "await"

    report["consensus"] = consensus_status
    report["quorum"] = quorum
    report["peer_receipts"] = len(peer_receipts)

    if consensus_status == "await":
        report["published"] = False
        report["awaiting_consensus"] = True
        return _build_window_output(
            report=report,
            status="awaiting_consensus",
            block=block,
            widx=widx,
            target_round=target_round,
            parent_digest=global_state.digest,
            next_digest=global_state.digest,
            next_round=target_round,
            parent_mcc=parent_mcc,
            published=False,
            rejected=False,
            shares=report.get("shares") or {},
            score_map=score_map,
            dg1="",
            used=list(receipt.used),
            n_updates=int(pending.get("n_updates") or 0),
            quorum=quorum,
            lane=lane,
            push_telemetry=False,
        )

    if (
        consensus_status == "publish"
        and not deadline_reached
        and reconciled_scores is not None
        and not pending.get("remerge_complete")
    ):
        # H2: Before locking terminal peer slashes, verify every agreed update is loadable;
        # retry on the next tick while before the deadline instead of publishing incomplete θ.
        retry_used = sorted(reconciled_used or receipt.used)
        with tempfile.TemporaryDirectory(prefix="honmono-dt-precheck-") as pre_tmp:
            pre_out = Path(pre_tmp) / "pre_next"
            pre_res, pre_complete = _remerge_agreed_updates(
                store=store,
                lane=lane,
                target_round=target_round,
                global_state=global_state,
                used_hotkeys=retry_used,
                agreed_digests=agreed_digests_map,
                agreed_scores=reconciled_scores,
                committed_repos=dict(pending.get("committed_repos") or {}),
                sync_scores=sync_scores,
                out_dir=pre_out,
            )
            if pre_complete and pre_res.used:
                store.put_pending_global(lane.value, pre_res.next_global.round_index, pre_out)
                pending["next_digest"] = pre_res.next_global.digest
                pending["next_round"] = pre_res.next_global.round_index
                pending["remerge_complete"] = True
                pending["remerged_used"] = list(pre_res.used)
                store.put_window_pending(lane.value, widx, pending)
            else:
                report["published"] = False
                report["awaiting_consensus"] = True
                report["reason"] = "incomplete_remerge_retry"
                return _build_window_output(
                    report=report,
                    status="awaiting_consensus",
                    block=block,
                    widx=widx,
                    target_round=target_round,
                    parent_digest=global_state.digest,
                    next_digest=global_state.digest,
                    next_round=target_round,
                    parent_mcc=parent_mcc,
                    published=False,
                    rejected=False,
                    shares=report.get("shares") or {},
                    score_map=score_map,
                    dg1="",
                    used=list(receipt.used),
                    n_updates=int(pending.get("n_updates") or 0),
                    quorum=quorum,
                    lane=lane,
                    push_telemetry=False,
                )

    # Terminal state reached: apply peers slashes & ratings ONCE (V6/F7).
    # F7: Pass ALL valid on-time delivered hotkeys (not just top-10 reconciled_scores) so
    # miners ranked 11+ are never punished as absent.
    eff_scores = reconciled_scores if reconciled_scores is not None else score_map
    delivered_all = set(pending.get("delivered_hotkeys") or ()) | set(score_map) | set(eff_scores)
    # PoC was already folded into score_map/eff_scores before consensus; avoid double-penalizing.
    neutral_poc_final = {hk: 1.0 for hk in poc_scores}
    _, local_shares = _apply_final_peers(
        peers_file,
        active_scores=eff_scores,
        sync_scores=sync_scores,
        poc_scores=neutral_poc_final,
        malformed_registered=malformed_registered,
        power=power,
        target_round=target_round,
        delivered_hotkeys=delivered_all,
    )
    # Issue 9: Under multi-validator consensus, pay the exact consensus-signed shares from
    # the agreed receipt so validators whose votes match ALWAYS emit identical chain weights,
    # independent of local peers.json history or optional local PoC corpora.
    signed_shares_map = (
        {str(k): float(v) for k, v in (pending.get("agreed_shares") or {}).items() if float(v) > 0.0}
        if isinstance(pending.get("agreed_shares"), dict) and pending.get("agreed_shares")
        else (
            {str(h): float(s) for h, s in receipt.shares if float(s) > 0.0}
            if (quorum >= 2 and receipt.shares)
            else {}
        )
    )
    final_shares = (
        signed_shares_map
        if (consensus_status == "publish" and signed_shares_map)
        else local_shares
    )
    report["shares"] = final_shares

    published = False
    rejected = False
    dg1 = ""
    # F4: One top-K set governs BOTH merge and pay — only paid hotkeys with sync >= 0.5 are merged.
    paid_final = sorted(hk for hk, sh in final_shares.items() if float(sh) > 0.0)
    used_final = (
        paid_final
        if paid_final
        else list(reconciled_used if reconciled_used is not None else receipt.used)
    )
    if consensus_status == "publish" and not paid_final:
        rejected = True
        report["published"] = False
        report["rejected"] = "no_paid_updates"
        consensus_status = "no_paid"
        store.clear_pending_global(lane.value, int(pending["next_round"]))

    if consensus_status == "publish":
        pending_dir = store.get_pending_global(lane.value, next_round)
        # If inputs were reconciled or paid set narrowed, re-merge deterministically over paid_final.
        with tempfile.TemporaryDirectory(prefix="honmono-dt-pub-") as tmp:
            pub_src = pending_dir
            remerge_complete = bool(pending.get("remerge_complete", reconciled_scores is None))
            already_remerged_exact = (
                bool(pending.get("remerge_complete"))
                and pub_src is not None
                and pub_src.is_dir()
                and set(used_final) == set(pending.get("remerged_used") or ())
            )
            need_remerge = (
                (not already_remerged_exact)
                and (
                    reconciled_scores is not None
                    or set(used_final) != set(receipt.used)
                    or pub_src is None
                    or not pub_src.is_dir()
                )
            )
            if need_remerge:
                committed_repos = dict(pending.get("committed_repos") or {})
                re_out = Path(tmp) / "reconciled_next"
                re_res, remerge_complete = _remerge_agreed_updates(
                    store=store,
                    lane=lane,
                    target_round=target_round,
                    global_state=global_state,
                    used_hotkeys=used_final,
                    agreed_digests=agreed_digests_map,
                    agreed_scores=reconciled_scores or {
                        hk: round(float(score_map.get(hk, 0.0)), int(DT_SCORE_DECIMALS))
                        for hk in used_final
                    },
                    committed_repos=committed_repos,
                    sync_scores=sync_scores,
                    out_dir=re_out,
                )
                gate = list(gate_batches)
                if not remerge_complete or not re_res.used:
                    # H2: NEVER publish or announce an incomplete re-merge missing agreed updates.
                    rejected = True
                    report["published"] = False
                    report["rejected"] = "incomplete_remerge"
                    next_digest = global_state.digest
                    next_round = target_round
                    store.clear_pending_global(lane.value, int(pending["next_round"]))
                else:
                    re_mcc, re_acc = holdout_metrics(re_res.next_global, gate, device=device)
                    if not check_regression(parent_mcc, re_mcc, eps):
                        rejected = True
                        report["published"] = False
                        report["rejected"] = "regression"
                        next_digest = global_state.digest
                        next_round = target_round
                        # Review 6 Low: Clear stale pending merge so this validator does not sit out.
                        store.clear_pending_global(lane.value, int(pending["next_round"]))
                    else:
                        pub_src = re_out
                        next_digest = re_res.next_global.digest
                        next_round = re_res.next_global.round_index
                        report["next_mcc"] = re_mcc
                        report["next_accuracy"] = re_acc
                        used_final = list(re_res.used)
            elif already_remerged_exact and pub_src is not None:
                # Re-verify regression on the Phase 2 agreed re-merge before publishing.
                gate = list(gate_batches)
                re_state = load_global(pub_src)
                re_mcc, re_acc = holdout_metrics(re_state, gate, device=device)
                if not check_regression(parent_mcc, re_mcc, eps):
                    rejected = True
                    report["published"] = False
                    report["rejected"] = "regression"
                    next_digest = global_state.digest
                    next_round = target_round
                    store.clear_pending_global(lane.value, int(pending["next_round"]))
                else:
                    next_digest = re_state.digest
                    next_round = re_state.round_index
                    report["next_mcc"] = re_mcc
                    report["next_accuracy"] = re_acc

            if not rejected and not remerge_complete:
                # H2 defense-in-depth: never publish or pin an incomplete merge.
                rejected = True
                report["published"] = False
                report["rejected"] = "incomplete_remerge"
                next_digest = global_state.digest
                next_round = target_round
                store.clear_pending_global(lane.value, int(pending["next_round"]))

            if not rejected and pub_src is not None:
                try:
                    from honmono.dt.materialize import (
                        materialize_serving_package,
                        smoke_serving_package,
                    )

                    smoke_root = Path(tmp) / "serving_smoke"
                    materialize_serving_package(pub_src, smoke_root, lane=lane)
                    report["serving_smoke"] = smoke_serving_package(smoke_root, items=2)
                except Exception as exc:  # noqa: BLE001
                    rejected = True
                    report["published"] = False
                    report["rejected"] = "serving_smoke"
                    report["serving_smoke_error"] = str(exc)
                    next_digest = global_state.digest
                    next_round = target_round
                    dg1 = _encode_global_announcement(
                        store, lane, target_round, global_state.digest,
                        existing_globals=existing_globals,
                    )
                    store.clear_pending_global(lane.value, int(pending["next_round"]))
                    consensus_status = "smoke_fail"

                if not rejected:
                    content_digest = store.put_global(lane.value, next_round, pub_src)
                    pending_target = store.root / "pending" / lane.value / f"r{next_round}"
                    if pub_src.resolve() != pending_target.resolve():
                        store.put_pending_global(lane.value, next_round, pub_src)
                    published = True
                    report["published"] = True
                    report["store_digest"] = content_digest
                    report["next_digest"] = next_digest
                    report["next_round"] = next_round
                    # Record round winner sketches so replaying this round's winning delta
                    # onto the next round is caught by cross-round anti-copy.
                    with contextlib.suppress(Exception):
                        from honmono.dt.admission import projection_vector

                        w_digs: dict[str, str] = {}
                        w_projs: dict[str, list[float]] = {}
                        for hk_w in used_final:
                            up_p = store._update_dir(lane.value, target_round, hk_w)  # noqa: SLF001
                            if up_p.is_dir():
                                u_w = load_update(up_p)
                                w_digs[hk_w] = tensors_digest(u_w.tensors)
                                w_projs[hk_w] = (
                                    projection_vector(u_w.tensors).detach().cpu().float().tolist()
                                )
                        if w_digs or w_projs:
                            store.put_round_winner_sketches(
                                lane.value, target_round, digests=w_digs, projections=w_projs,
                            )
                    dg1 = _encode_global_announcement(
                        store, lane, next_round, next_digest,
                        existing_globals=existing_globals,
                    )
                    # G3 + Review 7 Low: Upload θ to HF BEFORE announcing dg2 on-chain, and on live
                    # chains treat a skipped upload (missing HF repo or write token) as a failure
                    # so an owner validator never pins a θ that exists only on its local disk.
                    uploaded = False
                    try:
                        from honmono.dt.hf_store import maybe_hf_store

                        hf = maybe_hf_store(store)
                        if hf is not None and hf.token:
                            ref = hf.push_global(lane.value, next_round, pub_src)
                            report["hf_uri"] = ref.as_uri()
                            hf.push_aggregate(lane.value, target_round, report)
                            uploaded = True
                        elif require_signed_receipts and announce_callback is not None:
                            report["hf_error"] = (
                                "upload skipped: HONMONO_DT_HF_REPO or HONMONO_DT_HF_TOKEN unset"
                            )
                        else:
                            uploaded = True
                    except Exception as exc:  # noqa: BLE001
                        report["hf_error"] = str(exc)
                    if announce_callback is not None and uploaded:
                        announce_callback(dg1)
    else:  # diverge
        rejected = True
        report["published"] = False
        report["rejected"] = "merge_diverge"
        next_digest = global_state.digest
        next_round = target_round
        dg1 = _encode_global_announcement(
            store, lane, target_round, global_state.digest,
            existing_globals=existing_globals,
        )
        store.clear_pending_global(lane.value, int(pending["next_round"]))

    store.put_aggregate(lane.value, target_round, report)
    store.clear_window_pending(lane.value, widx)

    if set_weights_callback is not None and not defer_weights:
        if published and final_shares:
            set_weights_callback(final_shares)
        elif rejected and report.get("rejected") == "merge_diverge":
            set_weights_callback({"__burn__": 1.0})

    status = "diverge" if (rejected and report.get("rejected") == "merge_diverge") else "ok"
    store.mark_window(
        lane.value,
        widx,
        {
            "published": published,
            "shares": final_shares if published else {},
            "round": target_round,
            "status": status,
        },
    )
    # Review 5 Low: prune old rounds so validator disk stays bounded.
    with contextlib.suppress(Exception):
        store.prune_old_rounds(lane.value, keep_rounds=DT_KEEP_ROUNDS)

    return _build_window_output(
        report=report,
        status=status,
        block=block,
        widx=widx,
        target_round=target_round,
        parent_digest=global_state.digest,
        next_digest=next_digest,
        next_round=next_round,
        parent_mcc=parent_mcc,
        published=published,
        rejected=rejected,
        shares=final_shares,
        score_map=score_map,
        dg1=dg1,
        used=used_final,
        n_updates=int(pending.get("n_updates") or 0),
        quorum=quorum,
        lane=lane,
    )


def _build_window_output(
    *,
    report: dict[str, Any],
    status: str,
    block: int,
    widx: int,
    target_round: int,
    parent_digest: str,
    next_digest: str,
    next_round: int,
    parent_mcc: float,
    published: bool,
    rejected: bool,
    shares: dict[str, float],
    score_map: dict[str, float],
    dg1: str,
    used: list[str],
    n_updates: int,
    quorum: int,
    lane: Lane,
    push_telemetry: bool = True,
) -> dict[str, Any]:
    out = {
        "status": status,
        "block": int(block),
        "window": widx,
        "round": target_round,
        "parent_digest": parent_digest,
        "next_digest": next_digest,
        "next_round": next_round,
        "parent_mcc": parent_mcc,
        "published": published,
        "rejected": rejected,
        "shares": shares,
        "scores": score_map,
        "commitment": dg1,
        "used": list(used),
        "n_updates": int(n_updates),
        "consensus": report.get("consensus"),
        "quorum": quorum,
        "allowlist": report.get("allowlist"),
        "blocked": report.get("blocked") or [],
        "incomplete_datasets": report.get("incomplete_datasets") or [],
        "undersized_datasets": report.get("undersized_datasets") or [],
        "low_capacity_blocked": report.get("low_capacity_blocked") or [],
        "miner_outcomes": report.get("miner_outcomes") or {},
        "architecture": report.get("architecture"),
    }
    if push_telemetry:
        try:
            from honmono.dt.report_api import push_dt_round_report

            push_dt_round_report({**report, **out})
        except Exception:  # noqa: BLE001
            pass
        try:
            from honmono.dt.telemetry import record_validator_window

            record_validator_window({**report, **out, "lane": lane.value})
        except Exception:  # noqa: BLE001
            pass
    return out


def run_validator_windows_offline(
    *,
    store: FileStore,
    lane: Lane,
    windows: int,
    peers_path: Path,
    holdout_batches,
    window_cfg: WindowConfig | None = None,
    device: str = "cpu",
    sync_block_offset: int | None = None,
) -> list[dict[str, Any]]:
    """Run sync phase after each put for ``windows`` successive indices."""
    cfg = window_cfg or WindowConfig()
    lane = Lane.parse(lane)
    offset = cfg.put_blocks if sync_block_offset is None else int(sync_block_offset)
    reports: list[dict[str, Any]] = []
    for w in range(int(windows)):
        block = w * cfg.window_blocks + offset
        reports.append(
            run_validator_window(
                store=store,
                lane=lane,
                block=block,
                window_cfg=cfg,
                peers_path=peers_path,
                holdout_batches=holdout_batches,
                device=device,
                merge_quorum=1,  # offline FileStore = solo validator
            )
        )
    return reports
