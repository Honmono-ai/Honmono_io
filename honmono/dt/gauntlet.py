"""Templar-style final scores: OpenSkill-lite, binary MA, sync, PoC gates."""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class PeerState:
    hotkey: str
    mu: float = 25.0  # skill mean (diagnostic tracking)
    sigma: float = 8.333
    binary_ma: float = 1.0  # F5: newcomers start at full participation on Day 1
    sync_score: float = 1.0
    poc_mu: float = 1.0
    last_active_round: int = -1


def ordinal(peer: PeerState) -> float:
    """Conservative skill estimate: ``mu - 3 * sigma`` style."""
    return float(peer.mu) - 3.0 * float(peer.sigma)


def update_openskill(
    peers: dict[str, PeerState],
    ranked_hotkeys: list[str],
    *,
    scores: dict[str, float] | None = None,
    k: float = 1.0,
    sigma_decay: float = 0.995,
) -> None:
    """Pairwise OpenSkill-lite: for each i strictly ranked above j, nudge μ by logistic.

    Higher rank index = worse. Equal scores are treated as ties (zero nudge, F5).
    Updates mu in place; gently shrinks sigma.
    """
    ranked = [hk for hk in ranked_hotkeys if hk in peers]
    for i, hi in enumerate(ranked):
        for j in range(i + 1, len(ranked)):
            hj = ranked[j]
            if scores is not None and abs(float(scores.get(hi, 0.0)) - float(scores.get(hj, 0.0))) <= 1e-12:
                continue
            pi = peers[hi]
            pj = peers[hj]
            diff = float(pi.mu) - float(pj.mu)
            nudge = float(k) / (1.0 + math.exp(diff))
            pi.mu = float(pi.mu) + nudge
            pj.mu = float(pj.mu) - nudge
    for hk in ranked:
        peer = peers[hk]
        peer.sigma = max(0.5, float(peer.sigma) * float(sigma_decay))


def update_binary_ma(peer: PeerState, score: float, alpha: float = 0.3) -> None:
    """EMA of ``sign(score)`` mapped into ``[0, 1]`` (positive → 1, else 0)."""
    target = 1.0 if float(score) > 0.0 else 0.0
    a = float(alpha)
    peer.binary_ma = max(0.0, min(1.0, (1.0 - a) * float(peer.binary_ma) + a * target))


def update_peer(peer: PeerState, score: float, *, ma_alpha: float = 0.3) -> PeerState:
    """Legacy helper used by ``validator_loop``: binary MA + μ nudge from LossScore."""
    update_binary_ma(peer, score, alpha=ma_alpha)
    peer.mu = float(peer.mu) + float(score)
    return peer


def sync_score(
    global_weights: dict[str, Any],
    local_or_update_delta: dict[str, Any] | list[float] | tuple[float, ...],
    sample_keys: int = 8,
    seed: int = 0,
    *,
    atol: float = 1e-3,
    rtol: float = 1e-2,
    good: float = 1.0,
    bad: float = 0.25,
) -> float:
    """Sample param keys; compare θ+Δ (or sync sample floats) vs expected.

    Returns ``good`` (1.0) if close enough, else ``bad`` decay.
    ``local_or_update_delta`` may be a full weight dict, a delta dict, or a
    flat ``sync_sample`` list of floats already extracted by the miner.
    """
    if isinstance(local_or_update_delta, (list, tuple)):
        sample = [float(x) for x in local_or_update_delta]
        if not sample or not global_weights:
            return float(bad)
        keys = sorted(global_weights)
        rng = random.Random(int(seed))
        chosen = keys if len(keys) <= sample_keys else rng.sample(keys, int(sample_keys))
        expected: list[float] = []
        for key in chosen:
            flat = _as_flat(global_weights[key])
            if flat:
                expected.append(float(flat[0]))
        n = min(len(sample), len(expected))
        if n == 0:
            return float(bad)
        ok = sum(1 for i in range(n) if _close(sample[i], expected[i], atol=atol, rtol=rtol))
        return float(good) if ok >= max(1, (n + 1) // 2) else float(bad)

    keys = sorted(set(global_weights) & set(local_or_update_delta))
    if not keys:
        return float(bad)
    rng = random.Random(int(seed))
    chosen = keys if len(keys) <= sample_keys else rng.sample(keys, int(sample_keys))
    ok = 0
    for key in chosen:
        gflat = _as_flat(global_weights[key])
        lflat = _as_flat(local_or_update_delta[key])
        if not gflat or not lflat:
            continue
        n = min(len(gflat), len(lflat), 4)
        matches = sum(
            1 for i in range(n) if _close(lflat[i], gflat[i], atol=atol, rtol=rtol)
        )
        if matches >= max(1, n // 2) or _close(lflat[0], gflat[0], atol=atol * 10, rtol=rtol):
            ok += 1
    return float(good) if ok >= max(1, (len(chosen) + 1) // 2) else float(bad)


def _as_flat(value: Any) -> list[float]:
    if value is None:
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, (list, tuple)):
        return [float(x) for x in value[:16]]
    try:
        flat = value.detach().cpu().float().flatten().tolist()  # type: ignore[attr-defined]
        return [float(x) for x in flat[:16]]
    except Exception:  # noqa: BLE001
        try:
            flat = value.reshape(-1).tolist()  # type: ignore[attr-defined]
            return [float(x) for x in flat[:16]]
        except Exception:  # noqa: BLE001
            return []


def _close(a: float, b: float, *, atol: float, rtol: float) -> bool:
    return abs(float(a) - float(b)) <= float(atol) + float(rtol) * abs(float(b))


def poc_ratio(score_on_assigned: float, score_on_random: float) -> float:
    """Pass/fail Proof-of-Compute check (F14).

    Returns ``1.0`` when the update improves BOTH the miner's assigned shard and
    other shards (proving real compute without overfitting), and ``0.0`` when it
    fails to improve its assigned shard or degrades other shards.
    """
    a = float(score_on_assigned)
    r = float(score_on_random)
    if a <= 0.0 or r <= 0.0:
        return 0.0
    return 1.0


def poc_weight(poc_mu: float, *, floor: float | None = None) -> float:
    """Map PoC pass/fail in [0, 1] into multiplier [floor, 1.0] (V7/F14)."""
    from honmono.dt.constants import DT_POC_FLOOR

    base = float(DT_POC_FLOOR if floor is None else floor)
    base = max(0.0, min(1.0, base))
    val = max(0.0, min(1.0, float(poc_mu)))
    return 1.0 if val >= 0.5 else base


def final_score(peer: PeerState) -> float:
    """``max(0, ordinal) * binary_ma * sync_score * poc_weight(poc_mu)``."""
    return (
        max(0.0, ordinal(peer))
        * float(peer.binary_ma)
        * float(peer.sync_score)
        * poc_weight(peer.poc_mu)
    )


def power_normalize(
    scores: dict[str, float],
    power: float = 2.0,
    *,
    top_k: int | None = None,
) -> dict[str, float]:
    """Keep positive only, optionally top-``top_k``, raise to ``power``, sum to 1."""
    positive = {
        k: float(v) for k, v in scores.items() if math.isfinite(float(v)) and float(v) > 0.0
    }
    if top_k is not None and int(top_k) > 0 and len(positive) > int(top_k):
        keep = sorted(positive, key=lambda hk: (-float(positive[hk]), hk))[: int(top_k)]
        positive = {k: positive[k] for k in keep}
    raised = {k: v ** float(power) for k, v in positive.items()}
    total = sum(raised.values())
    if total <= 0.0:
        return {k: 0.0 for k in scores}
    return {k: (raised[k] / total if k in raised else 0.0) for k in scores}


def apply_slashes(
    peer: PeerState,
    *,
    missed_put: bool = False,
    inactive_windows: int = 0,
    bad_sync: bool = False,
) -> None:
    """Apply configured participation/rating decay once per missed window (F7)."""
    from honmono.dt.constants import DT_SLASH_INACTIVE, DT_SLASH_MISS

    miss_factor = max(0.0, min(1.0, float(DT_SLASH_MISS)))
    inactive_keep = max(0.0, min(1.0, 1.0 - float(DT_SLASH_INACTIVE)))
    if missed_put:
        peer.binary_ma = float(peer.binary_ma) * miss_factor
    windows = max(0, int(inactive_windows))
    if windows:
        peer.binary_ma = float(peer.binary_ma) * (inactive_keep ** windows)
        peer.mu = float(peer.mu) * (0.95 ** windows)
    if bad_sync:
        peer.sync_score = float(peer.sync_score) * miss_factor
        peer.binary_ma = float(peer.binary_ma) * miss_factor


def _looks_like_peers(mapping: dict[str, Any]) -> bool:
    return any(isinstance(v, PeerState) for v in mapping.values())


def gauntlet_payout(
    peers_or_scores: dict[str, PeerState] | dict[str, float],
    scores_or_peers: dict[str, float] | dict[str, PeerState],
    *,
    sync_scores: dict[str, float] | None = None,
    poc_scores: dict[str, float] | None = None,
    round_index: int | None = None,
    power: float = 2.0,
    top_k: int | None = None,
    update_ratings: bool = True,
) -> dict[str, float]:
    """Update peer state from contributions and return payout weights.

    HARD CAP: Only the top-``top_k`` positive contributors (default ``DT_PAID_TOP`` = 10)
    are paid and merged. One Δ per hotkey per lane per put window; architecture fixed —
    not multi-model.
    receive non-zero shares. Accepts either:
    - new: ``gauntlet_payout(peers, contribution_scores, ...)``
    - legacy validator: ``gauntlet_payout(score_map, peers, power=...)``
    """
    from honmono.dt.constants import DT_PAID_TOP

    if _looks_like_peers(scores_or_peers) and not _looks_like_peers(peers_or_scores):
        contribution_scores = peers_or_scores  # type: ignore[assignment]
        peers = scores_or_peers  # type: ignore[assignment]
        # Validator already called update_peer; avoid double-updating MA.
        update_ratings = False
    else:
        peers = peers_or_scores  # type: ignore[assignment]
        contribution_scores = scores_or_peers  # type: ignore[assignment]

    sync_scores = sync_scores or {}
    poc_scores = poc_scores or {}
    contribution_scores = {
        str(k): (float(v) if math.isfinite(float(v)) else 0.0)
        for k, v in contribution_scores.items()
    }
    paid_top = DT_PAID_TOP if top_k is None else int(top_k)

    ranked = sorted(
        contribution_scores.keys(),
        key=lambda hk: (-float(contribution_scores.get(hk, 0.0)), hk),
    )
    for hk in ranked:
        if hk not in peers:
            peers[hk] = PeerState(hotkey=hk)

    if update_ratings:
        update_openskill(peers, ranked, scores=contribution_scores)
        for hk, score in contribution_scores.items():
            peer = peers.setdefault(hk, PeerState(hotkey=hk))
            update_binary_ma(peer, score)
            if hk in sync_scores:
                peer.sync_score = float(sync_scores[hk])
            if hk in poc_scores:
                peer.poc_mu = float(poc_scores[hk])
            if round_index is not None:
                peer.last_active_round = int(round_index)
    else:
        for hk in contribution_scores:
            peers.setdefault(hk, PeerState(hotkey=hk))
            if hk in sync_scores:
                peers[hk].sync_score = float(sync_scores[hk])
            if hk in poc_scores:
                peers[hk].poc_mu = float(poc_scores[hk])
            if round_index is not None:
                peers[hk].last_active_round = int(round_index)

    # 1) Admit: positive LossScore + sync/MA gates (V7/F14: PoC is a pass/fail gate).
    # 2) Select top-K by LossScore (who helped the model most; ties included fairly).
    # 3) Pay directly from THIS window's contribution score * participation * sync * PoC (F5)
    #    so new miners earn full merit pay on Day 1 with zero 4-week ramp or hotkey bias.
    admitted: dict[str, float] = {}
    for hk, score in contribution_scores.items():
        peer = peers[hk]
        if float(score) <= 0.0:
            continue
        if float(peer.sync_score) < 0.5:
            continue
        if float(peer.binary_ma) <= 0.0:
            continue
        admitted[hk] = float(score)

    if paid_top > 0 and len(admitted) > paid_top:
        keep = sorted(admitted, key=lambda hk: (-float(admitted[hk]), hk))[:paid_top]
        admitted = {hk: admitted[hk] for hk in keep}

    eligible: dict[str, float] = {}
    for hk, score in admitted.items():
        peer = peers[hk]
        eligible[hk] = (
            float(score)
            * float(peer.binary_ma)
            * float(peer.sync_score)
            * poc_weight(peer.poc_mu)
        )

    raw = {hk: eligible.get(hk, 0.0) for hk in contribution_scores}
    return power_normalize(raw, power=power, top_k=None)


def save_peers(path: Path | str, peers: dict[str, PeerState]) -> None:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = {hk: asdict(peer) for hk, peer in peers.items()}
    dest.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def load_peers(path: Path | str) -> dict[str, PeerState]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    out: dict[str, PeerState] = {}
    # Support both {hotkey: {...}} and {"peers": [...]} layouts.
    if isinstance(raw, dict) and isinstance(raw.get("peers"), list):
        items = raw["peers"]
        for item in items:
            peer = PeerState(
                hotkey=str(item.get("hotkey") or ""),
                mu=float(item.get("mu", item.get("rating", 25.0))),
                sigma=float(item.get("sigma", 8.333)),
                binary_ma=float(item.get("binary_ma", 0.5)),
                sync_score=float(item.get("sync_score", 1.0)),
                poc_mu=float(item.get("poc_mu", 1.0)),
                last_active_round=int(item.get("last_active_round", -1)),
            )
            if peer.hotkey:
                out[peer.hotkey] = peer
        return out
    for hk, data in raw.items():
        out[str(hk)] = PeerState(
            hotkey=str(data.get("hotkey") or hk),
            mu=float(data.get("mu", 25.0)),
            sigma=float(data.get("sigma", 8.333)),
            binary_ma=float(data.get("binary_ma", 0.5)),
            sync_score=float(data.get("sync_score", 1.0)),
            poc_mu=float(data.get("poc_mu", 1.0)),
            last_active_round=int(data.get("last_active_round", -1)),
        )
    return out
