"""Multi-validator merge consensus: agree on inputs (update set + rounded scores), not θ bytes (V2)."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from honmono.core.hashing import canonical_json, short_digest
from honmono.dt.constants import (
    DT_MAX_PLAUSIBLE_SCORE,
    DT_MAX_VALIDATOR_STAKE_SHARE,
    DT_QUORUM_STAKE_FRACTION,
    DT_SCORE_DECIMALS,
    DT_SCORE_DISAGREEMENT_CAP,
    MECHANISM_DT,
    scoring_params_digest,
)


@dataclass(frozen=True, slots=True)
class MergeReceipt:
    """Signed validator receipt agreeing on canonical merge inputs (V2).

    ``merge_digest`` hashes the agreed inputs (lane, window, round, parent,
    used hotkeys, update digests, rounded scores) — NOT ``next_digest``, so
    1e-7 floating-point drift on different CPUs does not split consensus.
    """

    lane: str
    round_index: int
    parent_digest: str
    next_digest: str
    used: tuple[str, ...]
    update_digests: tuple[tuple[str, str], ...]  # (committing_hotkey, content digest)
    scores: tuple[tuple[str, float], ...]
    merge_digest: str
    proposer: str = ""
    signature: str = ""
    window: int = 0
    available_updates: tuple[tuple[str, str], ...] = ()
    raw_scores: tuple[tuple[str, float], ...] = ()
    update_repos: tuple[tuple[str, str], ...] = ()
    mechanism: str = MECHANISM_DT
    params_digest: str = ""
    shares: tuple[tuple[str, float], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "lane": self.lane,
            "round": self.round_index,
            "window": self.window,
            "parent_digest": self.parent_digest,
            "next_digest": self.next_digest,
            "used": list(self.used),
            "update_digests": [[h, d] for h, d in self.update_digests],
            "scores": [[h, s] for h, s in self.scores],
            "merge_digest": self.merge_digest,
            "mechanism": self.mechanism,
        }
        if self.params_digest:
            payload["params_digest"] = self.params_digest
        if self.shares:
            payload["shares"] = [[h, s] for h, s in self.shares]
        if self.available_updates:
            payload["available_updates"] = [[h, d] for h, d in self.available_updates]
        if self.raw_scores:
            payload["raw_scores"] = [[h, s] for h, s in self.raw_scores]
        if self.update_repos:
            payload["update_repos"] = [[h, r] for h, r in self.update_repos]
        if self.proposer:
            payload["proposer"] = self.proposer
        if self.signature:
            payload["signature"] = self.signature
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MergeReceipt:
        used = tuple(str(x) for x in (data.get("used") or ()))
        updates = tuple(
            (str(a), str(b)) for a, b in (data.get("update_digests") or ())
        )
        scores = tuple(
            (str(a), float(b)) for a, b in (data.get("scores") or ())
        )
        avail = tuple(
            (str(a), str(b)) for a, b in (data.get("available_updates") or ())
        )
        raw_sc = tuple(
            (str(a), float(b)) for a, b in (data.get("raw_scores") or ())
        )
        repos = tuple(
            (str(a), str(b)) for a, b in (data.get("update_repos") or ())
        )
        shares_rows = tuple(
            (str(a), float(b)) for a, b in (data.get("shares") or ())
        )
        return cls(
            lane=str(data.get("lane") or ""),
            round_index=int(data.get("round") or 0),
            parent_digest=str(data.get("parent_digest") or ""),
            next_digest=str(data.get("next_digest") or ""),
            used=used,
            update_digests=updates,
            scores=scores,
            merge_digest=str(data.get("merge_digest") or ""),
            proposer=str(data.get("proposer") or ""),
            signature=str(data.get("signature") or ""),
            window=int(data.get("window") or 0),
            available_updates=avail,
            raw_scores=raw_sc,
            update_repos=repos,
            mechanism=str(data.get("mechanism") or ""),
            params_digest=str(data.get("params_digest") or ""),
            shares=shares_rows,
        )


def compute_merge_digest(
    *,
    lane: str,
    round_index: int,
    parent_digest: str,
    next_digest: str = "",
    used: Sequence[str],
    update_digests: Mapping[str, str],
    scores: Mapping[str, float],
    window: int = 0,
    params_digest: str = "",
    shares: Mapping[str, float] | None = None,
) -> str:
    """Canonical hash over agreed inputs + final payout shares + settings fingerprint (V2/F16/Issue 9)."""
    del next_digest  # informational only; never part of consensus identity (V2)
    used_sorted = tuple(sorted(str(h) for h in used))
    updates = tuple(
        (hk, str(update_digests[hk]))
        for hk in used_sorted
        if hk in update_digests
    )
    score_rows = tuple(
        (hk, round(float(scores.get(hk, 0.0)), int(DT_SCORE_DECIMALS))) for hk in used_sorted
    )
    payload: dict[str, Any] = {
        "lane": str(lane),
        "window": int(window),
        "round": int(round_index),
        "parent_digest": str(parent_digest).lower(),
        "used": list(used_sorted),
        "update_digests": [[h, d.lower()] for h, d in updates],
        "scores": [[h, s] for h, s in score_rows],
    }
    if params_digest:
        payload["params_digest"] = str(params_digest).strip().lower()
    if shares:
        share_rows = sorted(
            (str(hk), round(float(v), 6))
            for hk, v in shares.items()
            if math.isfinite(float(v)) and float(v) > 0.0
        )
        if share_rows:
            payload["shares"] = [[h, s] for h, s in share_rows]
    return hashlib.sha256(canonical_json(payload)).hexdigest()


def build_receipt(
    *,
    lane: str,
    round_index: int,
    parent_digest: str,
    next_digest: str,
    used: Sequence[str],
    update_digests: Mapping[str, str],
    scores: Mapping[str, float],
    window: int = 0,
    available_updates: Mapping[str, str] | None = None,
    raw_scores: Mapping[str, float] | None = None,
    update_repos: Mapping[str, str] | None = None,
    params_digest: str | None = None,
    shares: Mapping[str, float] | None = None,
) -> MergeReceipt:
    used_sorted = tuple(sorted(str(h) for h in used))
    updates = tuple(
        (hk, str(update_digests.get(hk, ""))) for hk in used_sorted
    )
    score_rows = tuple(
        (hk, round(float(scores.get(hk, 0.0)), int(DT_SCORE_DECIMALS))) for hk in used_sorted
    )
    avail_map = available_updates if available_updates is not None else update_digests
    avail_rows = tuple(sorted((str(k), str(v)) for k, v in avail_map.items()))
    raw_map = raw_scores if raw_scores is not None else scores
    raw_rows = tuple(
        sorted((str(k), round(float(v), int(DT_SCORE_DECIMALS))) for k, v in raw_map.items())
    )
    repo_rows = tuple(
        sorted((str(k), str(v)) for k, v in (update_repos or {}).items() if str(v).strip())
    )
    share_rows = tuple(
        sorted(
            (str(k), round(float(v), 6))
            for k, v in (shares or {}).items()
            if math.isfinite(float(v)) and float(v) > 0.0
        )
    )
    p_dig = scoring_params_digest() if params_digest is None else str(params_digest).strip().lower()
    merge = compute_merge_digest(
        lane=lane,
        round_index=round_index,
        parent_digest=parent_digest,
        next_digest=next_digest,
        used=used_sorted,
        update_digests=dict(updates),
        scores=dict(score_rows),
        window=window,
        params_digest=p_dig,
        shares=dict(share_rows) if share_rows else None,
    )
    return MergeReceipt(
        lane=str(lane),
        round_index=int(round_index),
        parent_digest=str(parent_digest),
        next_digest=str(next_digest),
        used=used_sorted,
        update_digests=updates,
        scores=score_rows,
        merge_digest=merge,
        window=int(window),
        available_updates=avail_rows,
        raw_scores=raw_rows,
        update_repos=repo_rows,
        params_digest=p_dig,
        shares=share_rows,
    )


def receipts_agree(a: MergeReceipt, b: MergeReceipt) -> bool:
    """Receipts agree when their canonical input-agreement merge_digest matches (V2)."""
    return a.merge_digest == b.merge_digest


def short_merge_digest(receipt: MergeReceipt) -> str:
    return short_digest(receipt.merge_digest)


def dump_receipt(path: str | Any, receipt: MergeReceipt) -> None:
    from pathlib import Path

    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(receipt.to_dict(), indent=2, sort_keys=True), encoding="utf-8")


def load_receipt(path: str | Any) -> MergeReceipt:
    from pathlib import Path

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "receipt" in data and isinstance(data["receipt"], dict):
        data = data["receipt"]
    return MergeReceipt.from_dict(data)


def _dedup_receipts(local: MergeReceipt, peers: Sequence[MergeReceipt]) -> list[MergeReceipt]:
    """One vote per proposer (local always included first)."""
    out: list[MergeReceipt] = [local]
    seen: set[str] = {local.proposer} if local.proposer else set()
    for peer in peers:
        if peer.proposer:
            if peer.proposer in seen:
                continue
            seen.add(peer.proposer)
        out.append(peer)
    return out


def _receipt_weight(
    receipt: MergeReceipt,
    stake_by_hotkey: Mapping[str, float] | None,
) -> float:
    if stake_by_hotkey and receipt.proposer:
        return max(0.0, float(stake_by_hotkey.get(receipt.proposer, 0.0)))
    return 1.0


def _weighted_median(pairs: Sequence[tuple[float, float]]) -> float:
    """Symmetric stake-weighted median over (value, weight) pairs."""
    ordered = sorted(pairs, key=lambda kv: kv[0])
    total = sum(max(0.0, w) for _, w in ordered)
    if total <= 0.0:
        mid = len(ordered) // 2
        if len(ordered) % 2 == 0 and mid > 0:
            return (ordered[mid - 1][0] + ordered[mid][0]) / 2.0
        return ordered[mid][0]
    acc = 0.0
    half = total / 2.0
    for idx, (val, w) in enumerate(ordered):
        acc += max(0.0, w)
        if abs(acc - half) <= 1e-12 and idx + 1 < len(ordered):
            return (val + ordered[idx + 1][0]) / 2.0
        if acc > half:
            return val
    return ordered[-1][0]


def _capped_weights(
    raw_weights: Sequence[float],
    *,
    max_share: float = DT_MAX_VALIDATOR_STAKE_SHARE,
) -> list[float]:
    """Cap any single validator's weight share so >50% stake cannot unilaterally dictate scores (Issue 4).

    - With 2 validators: each gets 50% (exact midpoint instead of 51% winner-take-all).
    - With >=3 validators: iterative water-filling caps each validator at ``max_share`` (default 45%).
    """
    n = len(raw_weights)
    if n == 0:
        return []
    cleaned = [max(0.0, float(w)) for w in raw_weights]
    total = sum(cleaned)
    if total <= 0.0:
        return [1.0 / n] * n
    if n == 1:
        return [1.0]
    if n == 2:
        # Both must have positive weight to participate; equal 50/50 avoids single-validator dictation.
        return [0.5 if w > 0.0 else 0.0 for w in cleaned]
    cap = max(1.0 / n, min(0.49, float(max_share)))
    shares = [w / total for w in cleaned]
    fixed = [False] * n
    for _ in range(n):
        over = [i for i in range(n) if not fixed[i] and shares[i] > cap + 1e-12]
        if not over:
            break
        for i in over:
            shares[i] = cap
            fixed[i] = True
        remaining_budget = max(0.0, 1.0 - sum(shares[i] for i in range(n) if fixed[i]))
        free_idx = [i for i in range(n) if not fixed[i]]
        free_sum = sum(cleaned[i] for i in free_idx)
        if not free_idx or free_sum <= 0.0:
            break
        for i in free_idx:
            shares[i] = remaining_budget * (cleaned[i] / free_sum)
    s = sum(shares)
    return [x / s for x in shares] if s > 0.0 else [1.0 / n] * n


def reconcile_inputs(
    local: MergeReceipt,
    peers: Sequence[MergeReceipt],
    *,
    quorum: int,
    stake_by_hotkey: Mapping[str, float] | None = None,
    stake_fraction: float | None = None,
    max_validator_share: float | None = None,
    disagreement_cap: float | None = None,
) -> tuple[dict[str, str], dict[str, float]] | None:
    """Agree on the update set and capped-median scores with rough-agreement checks (V2/F1/Issue 4/9).

    - Rejects peer receipts missing or mismatching ``params_digest`` (Issue 9).
    - Caps any single validator's weight in the median (default 45% for >=3 validators, 50% for 2) so
      one majority-stake validator cannot unilaterally set every score (Issue 4).
    - Requires >= ``quorum`` validators and >50% of capped weight to agree within ``disagreement_cap``
      of the median AND (for positive scores) to agree that the score is positive (Issue 4).
    """
    deduped = _dedup_receipts(local, peers)
    # Issue 9: Reject receipts with missing or mismatched settings fingerprint.
    want_params = local.params_digest.strip().lower()
    if want_params:
        all_receipts = [
            r for r in deduped if r.params_digest.strip().lower() == want_params
        ]
    else:
        all_receipts = deduped
    if len(all_receipts) < max(1, int(quorum)):
        return None
    use_stake = bool(stake_by_hotkey and any(r.proposer in stake_by_hotkey for r in all_receipts))
    raw_weights = [
        _receipt_weight(r, stake_by_hotkey) if use_stake else 1.0
        for r in all_receipts
    ]
    if sum(raw_weights) <= 0.0:
        return None
    cap_share = float(
        DT_MAX_VALIDATOR_STAKE_SHARE if max_validator_share is None else max_validator_share
    )
    weights = _capped_weights(raw_weights, max_share=cap_share)
    total_w = sum(weights)
    if total_w <= 0.0:
        return None
    frac = float(DT_QUORUM_STAKE_FRACTION if stake_fraction is None else stake_fraction)
    spread_cap = float(
        DT_SCORE_DISAGREEMENT_CAP if disagreement_cap is None else disagreement_cap
    )

    # 1) Update set agreement: keep (hotkey, digest) observed by majority capped weight & >= quorum.
    obs_weight: dict[tuple[str, str], float] = {}
    obs_count: dict[tuple[str, str], int] = {}
    for receipt, w in zip(all_receipts, weights, strict=True):
        entries = receipt.available_updates or receipt.update_digests
        seen_pairs: set[tuple[str, str]] = set()
        for hk, dig in entries:
            pair = (str(hk), str(dig).lower())
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            obs_weight[pair] = obs_weight.get(pair, 0.0) + w
            obs_count[pair] = obs_count.get(pair, 0) + 1

    agreed_digests: dict[str, str] = {}
    by_hk: dict[str, list[tuple[str, float, int]]] = {}
    for (hk, dig), w in obs_weight.items():
        by_hk.setdefault(hk, []).append((dig, w, obs_count[(hk, dig)]))
    for hk, cands in sorted(by_hk.items()):
        best_dig, best_w, best_c = max(cands, key=lambda x: (x[1], x[2], x[0]))
        if best_c >= max(1, int(quorum)) and best_w > total_w / 2.0 and (best_w / total_w) >= frac - 1e-12:
            agreed_digests[hk] = best_dig

    # 2) Score agreement (F1 + Issue 4): capped-weight median over immutable raw_scores with
    # plausible-score bound, majority-scored requirement, positive-agreement check, and spread cap.
    max_sc = float(DT_MAX_PLAUSIBLE_SCORE)
    score_samples: dict[str, list[tuple[float, float]]] = {}
    score_weight: dict[str, float] = {}
    score_count: dict[str, int] = {}
    for receipt, w in zip(all_receipts, weights, strict=True):
        r_scores = dict(receipt.raw_scores or receipt.scores)
        r_digests = dict(receipt.available_updates or receipt.update_digests)
        for hk, dig in agreed_digests.items():
            if hk in r_scores and str(r_digests.get(hk, "")).lower() == dig:
                val = float(r_scores[hk])
                if math.isfinite(val) and abs(val) <= max_sc:
                    score_samples.setdefault(hk, []).append((val, w))
                    score_weight[hk] = score_weight.get(hk, 0.0) + w
                    score_count[hk] = score_count.get(hk, 0) + 1

    agreed_scores: dict[str, float] = {}
    final_digests: dict[str, str] = {}
    q_min = max(1, int(quorum))
    for hk in sorted(agreed_digests):
        samples = score_samples.get(hk)
        sw = score_weight.get(hk, 0.0)
        sc = score_count.get(hk, 0)
        if not samples:
            continue
        if sc < q_min or sw <= total_w / 2.0 or (sw / total_w) < frac - 1e-12:
            continue
        med = _weighted_median(samples)
        # Issue 4: Require rough agreement — at least quorum validators and >50% of participating
        # capped weight must lie within spread_cap of the median.
        close_w = sum(w for val, w in samples if abs(val - med) <= spread_cap + 1e-12)
        close_c = sum(1 for val, _w in samples if abs(val - med) <= spread_cap + 1e-12)
        if close_c < q_min or close_w <= sw / 2.0:
            continue
        # Issue 4: For positive scores, require >= quorum validators & >50% capped weight to
        # agree that the update is actually positive (a single high outlier cannot flip negatives).
        if med > 0.0:
            pos_w = sum(w for val, w in samples if val > 0.0)
            pos_c = sum(1 for val, _w in samples if val > 0.0)
            if pos_c < q_min or pos_w <= sw / 2.0:
                continue
        agreed_scores[hk] = round(med, int(DT_SCORE_DECIMALS))
        final_digests[hk] = agreed_digests[hk]

    return final_digests, agreed_scores


def quorum_reached(
    receipts: Sequence[MergeReceipt],
    *,
    quorum: int,
    reference: MergeReceipt | None = None,
) -> tuple[bool, list[MergeReceipt], list[MergeReceipt]]:
    """Return (ok, agreeing, dissenting) vs ``reference`` (or first receipt)."""
    if not receipts:
        return False, [], []
    ref = reference or receipts[0]
    agreeing = [r for r in receipts if receipts_agree(ref, r)]
    dissenting = [r for r in receipts if not receipts_agree(ref, r)]
    unique = {r.merge_digest: r for r in agreeing}
    ok = len(unique) >= 1 and len(agreeing) >= int(quorum)
    return ok, agreeing, dissenting


def decide_publish(
    local: MergeReceipt,
    peers: Sequence[MergeReceipt],
    *,
    quorum: int,
    stake_by_hotkey: Mapping[str, float] | None = None,
    total_validators: int | None = None,
    total_stake: float | None = None,
    stake_fraction: float | None = None,
    min_stake: float | None = None,
    deadline_reached: bool = False,
    wait_for_close: bool = False,
) -> str:
    """``publish`` | ``await`` | ``diverge`` (V2/F3).

    - Groups by input-agreement ``merge_digest`` (not bit-identical ``next_digest``).
    - Counts ONLY agreeing receipts toward ``quorum`` (dissenting receipts never satisfy quorum).
    - Uses stake fraction against active reporting validator stake with an absolute
      ``min_stake`` floor (F3) so idle non-DT permit holders cannot stall liveness and
      tiny stake cabals cannot publish alone.
    - Does not prematurely diverge on arrival order while unreported peers can still form a majority.
    """
    q = max(1, int(quorum))
    all_receipts = _dedup_receipts(local, peers)
    if q == 1 and not peers:
        return "publish"

    use_stake = bool(stake_by_hotkey and any(r.proposer in stake_by_hotkey for r in all_receipts))
    frac = float(DT_QUORUM_STAKE_FRACTION if stake_fraction is None else stake_fraction)

    bucket_weight: dict[str, float] = {}
    bucket_count: dict[str, int] = {}
    for receipt in all_receipts:
        key = receipt.merge_digest
        w = _receipt_weight(receipt, stake_by_hotkey) if use_stake else 1.0
        bucket_weight[key] = bucket_weight.get(key, 0.0) + w
        bucket_count[key] = bucket_count.get(key, 0) + 1

    if not bucket_weight:
        return "await"

    observed_weight = sum(bucket_weight.values())
    if use_stake:
        if total_stake is not None and float(total_stake) > 0.0:
            denom_weight = max(observed_weight, float(total_stake))
        else:
            known_stake = sum(max(0.0, float(v)) for v in (stake_by_hotkey or {}).values())
            denom_weight = max(observed_weight, known_stake)
    else:
        denom_weight = (
            max(float(len(all_receipts)), float(total_validators))
            if total_validators is not None and int(total_validators) > 0
            else observed_weight
        )

    winner = max(bucket_weight, key=lambda k: (bucket_weight[k], bucket_count[k]))
    win_w = bucket_weight[winner]
    win_c = bucket_count[winner]
    local_key = local.merge_digest

    # Agreeing receipts must satisfy count quorum, strict majority of active stake, AND floor (F3).
    meets_floor = (not use_stake) or (min_stake is None) or (win_w >= float(min_stake) - 1e-12)
    has_quorum = (
        win_c >= q
        and denom_weight > 0.0
        and win_w > (denom_weight / 2.0)
        and (win_w / denom_weight) >= frac - 1e-12
        and meets_floor
    )
    # Wait if more peers can still arrive before the fixed vote-close block (F12).
    all_reported = (
        total_validators is not None
        and int(total_validators) >= q
        and len(all_receipts) >= int(total_validators)
    )
    if wait_for_close and not deadline_reached and not all_reported:
        return "await"
    if has_quorum:
        return "publish" if local_key == winner else "diverge"

    if deadline_reached or all_reported:
        return "diverge"
    return "await"


def receipt_merge_digest_valid(receipt: MergeReceipt) -> bool:
    """Recompute ``merge_digest`` from the receipt's own fields and refuse any mismatch (G2/F1/F16)."""
    if not receipt.lane or not receipt.merge_digest:
        return False
    used_list = [str(h) for h in receipt.used]
    if len(used_list) != len(set(used_list)):
        return False
    max_sc = float(DT_MAX_PLAUSIBLE_SCORE)
    for _h, sc in receipt.scores:
        if not math.isfinite(float(sc)) or abs(float(sc)) > max_sc:
            return False
    for _h, sc in receipt.raw_scores:
        if not math.isfinite(float(sc)) or abs(float(sc)) > max_sc:
            return False
    for _h, sh in receipt.shares:
        if not math.isfinite(float(sh)) or float(sh) < 0.0 or float(sh) > 1.0 + 1e-6:
            return False
    recomputed = compute_merge_digest(
        lane=receipt.lane,
        round_index=receipt.round_index,
        parent_digest=receipt.parent_digest,
        used=used_list,
        update_digests={str(h): str(d) for h, d in receipt.update_digests},
        scores={str(h): float(s) for h, s in receipt.scores},
        window=receipt.window,
        params_digest=receipt.params_digest,
        shares={str(h): float(s) for h, s in receipt.shares} if receipt.shares else None,
    )
    return receipt.merge_digest.strip().lower() == recomputed.lower()


def receipt_signing_payload(receipt: MergeReceipt) -> bytes:
    """Canonical SHA-256 signing payload covering all receipt fields except signature (Issue 9)."""
    body: dict[str, Any] = {
        "v": 3,
        "mechanism": str(receipt.mechanism),
        "lane": str(receipt.lane),
        "round": int(receipt.round_index),
        "window": int(receipt.window),
        "proposer": str(receipt.proposer),
        "parent_digest": str(receipt.parent_digest).strip().lower(),
        "next_digest": str(receipt.next_digest).strip().lower(),
        "merge_digest": str(receipt.merge_digest).strip().lower(),
        "used": [str(h) for h in receipt.used],
        "update_digests": [[str(h), str(d).strip().lower()] for h, d in receipt.update_digests],
        "scores": [
            [str(h), round(float(s), int(DT_SCORE_DECIMALS))] for h, s in receipt.scores
        ],
        "available_updates": [
            [str(h), str(d).strip().lower()] for h, d in receipt.available_updates
        ],
        "raw_scores": [
            [str(h), round(float(s), int(DT_SCORE_DECIMALS))] for h, s in receipt.raw_scores
        ],
        "update_repos": [[str(h), str(r)] for h, r in receipt.update_repos],
    }
    if receipt.params_digest:
        body["params_digest"] = str(receipt.params_digest).strip().lower()
    if receipt.shares:
        body["shares"] = [[str(h), round(float(s), 6)] for h, s in receipt.shares]
    digest = hashlib.sha256(canonical_json(body)).hexdigest()
    return f"honmono:receipt:v3:{digest}".encode()


def sign_receipt(receipt: MergeReceipt, signer: Any) -> MergeReceipt:
    proposer = str(getattr(signer, "address", "") or receipt.proposer)
    merge_digest = receipt.merge_digest
    if not merge_digest:
        merge_digest = compute_merge_digest(
            lane=receipt.lane,
            round_index=receipt.round_index,
            parent_digest=receipt.parent_digest,
            used=receipt.used,
            update_digests={str(h): str(d) for h, d in receipt.update_digests},
            scores={str(h): float(s) for h, s in receipt.scores},
            window=receipt.window,
            params_digest=receipt.params_digest,
            shares={str(h): float(s) for h, s in receipt.shares} if receipt.shares else None,
        )
    mech = str(receipt.mechanism or MECHANISM_DT)
    unsigned = MergeReceipt(
        lane=receipt.lane,
        round_index=receipt.round_index,
        parent_digest=receipt.parent_digest,
        next_digest=receipt.next_digest,
        used=receipt.used,
        update_digests=receipt.update_digests,
        scores=receipt.scores,
        merge_digest=merge_digest,
        proposer=proposer,
        signature="",
        window=receipt.window,
        available_updates=receipt.available_updates,
        raw_scores=receipt.raw_scores,
        update_repos=receipt.update_repos,
        mechanism=mech,
        params_digest=receipt.params_digest,
        shares=receipt.shares,
    )
    signature = signer.sign(receipt_signing_payload(unsigned))
    return MergeReceipt(
        lane=unsigned.lane,
        round_index=unsigned.round_index,
        parent_digest=unsigned.parent_digest,
        next_digest=unsigned.next_digest,
        used=unsigned.used,
        update_digests=unsigned.update_digests,
        scores=unsigned.scores,
        merge_digest=unsigned.merge_digest,
        proposer=unsigned.proposer,
        signature=signature,
        window=unsigned.window,
        available_updates=unsigned.available_updates,
        raw_scores=unsigned.raw_scores,
        update_repos=unsigned.update_repos,
        mechanism=unsigned.mechanism,
        params_digest=unsigned.params_digest,
        shares=unsigned.shares,
    )


def receipt_signature_ok(
    receipt: MergeReceipt,
    *,
    allow_dev: bool = False,
    require: bool = False,
) -> bool:
    if not receipt_merge_digest_valid(receipt):
        return False
    if require and str(receipt.mechanism or "") != MECHANISM_DT:
        return False
    if require and not str(receipt.params_digest or "").strip():
        return False
    if receipt.mechanism and str(receipt.mechanism) != MECHANISM_DT:
        return False
    if not receipt.signature or not receipt.proposer:
        return not require
    try:
        from honmono.chain.wallet import verify

        return bool(
            verify(
                receipt.proposer,
                receipt_signing_payload(receipt),
                receipt.signature,
                allow_dev=allow_dev,
            )
        )
    except Exception:  # noqa: BLE001
        return False
