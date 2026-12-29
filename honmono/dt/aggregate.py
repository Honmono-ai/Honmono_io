"""Robust score-weighted aggregation of miner deltas → θ_{t+1}."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch

from honmono.dt.constants import (
    DT_AGG_LR,
    DT_CLIP_NORM,
    DT_MEDIAN_SCALE,
    DT_PAID_TOP,
    DT_POWER,
    DT_TRIM_FRACTION,
)
from honmono.dt.score import ContributionScore
from honmono.dt.state import GlobalState, save_global
from honmono.dt.update import WeightUpdate


@dataclass(frozen=True, slots=True)
class AggregateResult:
    next_global: GlobalState
    used: list[str]
    dropped: list[str]
    weights: dict[str, float]


def _flag(raw: str | bool) -> bool:
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def _is_buffer_key(key: str) -> bool:
    return key.endswith("num_batches_tracked")


def _l2(delta: dict[str, torch.Tensor]) -> float:
    # H3: Accumulate L2 norm in float64 across sorted keys with math.fsum so AVX2/AVX-512/ARM
    # float32 SIMD reduction-order differences never split merge hashes across CPUs.
    parts: list[float] = []
    for key in sorted(delta):
        if _is_buffer_key(key):
            continue
        parts.append(float(delta[key].detach().cpu().double().pow(2).sum().item()))
    return math.fsum(parts) ** 0.5


def _clip(delta: dict[str, torch.Tensor], max_norm: float) -> dict[str, torch.Tensor]:
    norm = _l2(delta)
    if norm <= max_norm or norm <= 0:
        return {k: v.detach().cpu().double().contiguous() for k, v in delta.items()}
    scale = float(max_norm) / float(norm)
    return {k: (v.detach().cpu().double() * scale).contiguous() for k, v in delta.items()}


def _median_relative_scale(
    deltas: list[dict[str, torch.Tensor]],
) -> list[dict[str, torch.Tensor]]:
    """Scale each Δ so its L2 matches the median L2 (float64 deterministic; H3)."""
    if len(deltas) < 2:
        return deltas
    norms = [_l2(d) for d in deltas]
    positive = sorted(n for n in norms if n > 1e-12)
    if not positive:
        return deltas
    mid = positive[len(positive) // 2]
    out: list[dict[str, torch.Tensor]] = []
    for delta, norm in zip(deltas, norms, strict=True):
        if norm <= 1e-12:
            out.append({k: v.detach().cpu().double().contiguous() for k, v in delta.items()})
            continue
        scale = float(mid) / float(norm)
        out.append({k: (v.detach().cpu().double() * scale).contiguous() for k, v in delta.items()})
    return out


def _trim_weighted(
    weighted: list[tuple[float, dict[str, torch.Tensor], str]],
    trim_fraction: float,
) -> list[tuple[float, dict[str, torch.Tensor], str]]:
    """Drop the lowest-weight tail only so the best update stays in the merge (D9)."""
    n = len(weighted)
    if n < 3 or trim_fraction <= 0:
        return weighted
    k = int(n * float(trim_fraction))
    if k <= 0 or k >= n:
        return weighted
    ordered = sorted(weighted, key=lambda row: row[0])
    return ordered[k:]


def aggregate_updates(
    global_state: GlobalState,
    updates: list[WeightUpdate],
    scores: list[ContributionScore],
    *,
    out: Path,
    clip_norm: float = DT_CLIP_NORM,
    lr: float = DT_AGG_LR,
    power: float = DT_POWER,
    trim_fraction: float = DT_TRIM_FRACTION,
    top_k: int | None = None,
    allow_hotkeys: set[str] | None = None,
    hotkeys: list[str] | None = None,
    score_override: dict[str, float] | None = None,
    round_scores: bool = True,
) -> AggregateResult:
    """Merge positive deltas. HARD CAP: only top-``top_k`` (default ``DT_PAID_TOP``=10) enter θ.

    Product rule: one Δ per hotkey per lane per put window; architecture fixed — not multi-model.

    When ``allow_hotkeys`` is set (e.g. Gauntlet payout winners), only those merge.
    When ``hotkeys`` is provided, each update is keyed by its verified committing hotkey (V1).
    When ``round_scores`` is True (default), weights use scores rounded to ``DT_SCORE_DECIMALS``
    in sorted hotkey order so validators with minor float drift derive identical merges (V2).
    """
    from honmono.dt.constants import DT_SCORE_DECIMALS
    from honmono.dt.determinism import pin_determinism

    pin_determinism()
    by_hotkey: dict[str, float] = {s.hotkey: float(s.score) for s in scores}
    if score_override is not None:
        for hk, val in score_override.items():
            by_hotkey[str(hk)] = float(val)
    used: list[str] = []
    dropped: list[str] = []
    weighted: list[tuple[float, dict[str, torch.Tensor], str]] = []
    paid_top = DT_PAID_TOP if top_k is None else int(top_k)

    paired = (
        list(zip(hotkeys, updates, strict=True))
        if hotkeys is not None
        else [(u.manifest.hotkey or "unknown", u) for u in updates]
    )
    # Deterministic sorted order by committing hotkey; keep at most one update per hotkey (V1/V2).
    paired.sort(key=lambda item: item[0])
    seen_hotkeys: set[str] = set()

    for hotkey, update in paired:
        if hotkey in seen_hotkeys:
            dropped.append(hotkey)
            continue
        seen_hotkeys.add(hotkey)
        if allow_hotkeys is not None and hotkey not in allow_hotkeys:
            dropped.append(hotkey)
            continue
        raw_score = by_hotkey.get(hotkey)
        if raw_score is None:
            dropped.append(hotkey)
            continue
        eff_score = (
            round(float(raw_score), int(DT_SCORE_DECIMALS)) if round_scores else float(raw_score)
        )
        if not (eff_score > 0.0):
            dropped.append(hotkey)
            continue
        try:
            delta = update.as_delta(global_state)
        except ValueError:
            dropped.append(hotkey)
            continue
        if any(not torch.isfinite(t.float()).all() for t in delta.values()):
            dropped.append(hotkey)
            continue
        # Reject deltas that would poison BatchNorm running_var into <= 0.
        bn_poison = False
        for key, base in global_state.weights.items():
            if key.endswith("running_var"):
                cand_var = base.detach().cpu().float() + delta[key].detach().cpu().float()
                if bool((cand_var <= 1e-6).any().item()):
                    bn_poison = True
                    break
        if bn_poison:
            dropped.append(hotkey)
            continue
        weight = eff_score ** float(power)
        weighted.append((weight, delta, hotkey))
        used.append(hotkey)

    # Keep only top-N by contribution weight before trim/average.
    if paid_top > 0 and len(weighted) > paid_top:
        weighted.sort(key=lambda row: (-row[0], row[2]))
        keep = {hk for _, _, hk in weighted[:paid_top]}
        for _, _, hk in weighted[paid_top:]:
            dropped.append(hk)
        weighted = sorted(weighted[:paid_top], key=lambda row: row[2])
        used = [hk for hk in sorted(used) if hk in keep]

    if _flag(DT_MEDIAN_SCALE) and len(weighted) >= 2:
        scaled = _median_relative_scale([d for _, d, _ in weighted])
        weighted = [
            (w, _clip(d, clip_norm), hk)
            for (w, _, hk), d in zip(weighted, scaled, strict=True)
        ]
    else:
        weighted = [(w, _clip(d, clip_norm), hk) for w, d, hk in weighted]

    if not weighted:
        # No useful updates: publish an identical checkpoint with round+1.
        nxt = save_global(
            out,
            lane=global_state.lane,
            round_index=global_state.round_index + 1,
            weights=global_state.weights,
            meta={**global_state.meta, "note": "no positive updates"},
        )
        return AggregateResult(nxt, used, dropped, {})

    # Review 6 Low: When merging an already-capped/paid allowlist set, skip tail-trimming
    # so all top-K paid updates enter θ (no 10th paid update silently dropped).
    eff_trim = 0.0 if allow_hotkeys is not None else float(trim_fraction)
    kept = _trim_weighted(weighted, eff_trim)
    # Sort kept by hotkey so floating-point summation order is deterministic across hosts (V2).
    kept = sorted(kept, key=lambda row: row[2])
    kept_set = {row[2] for row in kept}
    trimmed_out = [hk for _, _, hk in weighted if hk not in kept_set]
    if trimmed_out:
        dropped.extend(trimmed_out)
        used = [hk for hk in sorted(used) if hk in kept_set]

    total_w = math.fsum(float(w) for w, _, _ in kept)
    # H3: Accumulate weighted deltas in float64 and cast to float32 once at the end so
    # different CPU SIMD widths produce bit-identical θ_{t+1} weights and SHA-256 digests.
    agg = {k: torch.zeros_like(v, dtype=torch.float64) for k, v in global_state.weights.items()}
    for weight, delta, _hk in kept:
        share = float(weight) / float(total_w)
        for key in agg:
            agg[key] = agg[key] + share * delta[key].detach().cpu().double()

    next_weights: dict[str, torch.Tensor] = {}
    for key in global_state.weights:
        if _is_buffer_key(key):
            next_weights[key] = global_state.weights[key].detach().cpu().clone().contiguous()
            continue
        merged = (global_state.weights[key].detach().cpu().double() + float(lr) * agg[key]).float()
        if key.endswith("running_var"):
            merged = merged.clamp(min=1e-6)
        next_weights[key] = merged.contiguous()
    nxt = save_global(
        out,
        lane=global_state.lane,
        round_index=global_state.round_index + 1,
        weights=next_weights,
        meta={
            **global_state.meta,
            "parent_digest": global_state.digest,
            "contributors": used,
            "trim_fraction": eff_trim,
        },
    )
    weight_by_hk = {hk: w for w, _, hk in kept}
    shares = {hk: weight_by_hk[hk] / total_w for hk in used}
    return AggregateResult(nxt, used, dropped, shares)
