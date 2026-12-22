"""Admission gates: anti-Sybil (one hotkey per coldkey) and anti-copy (digest uniqueness)."""

from __future__ import annotations

import hashlib
from typing import Any

import torch

from honmono.dt.constants import DT_DUP_COSINE, DT_DUP_SUBSPACE_COSINE, DT_ONE_PER_COLDKEY
from honmono.dt.update import WeightUpdate


def _flag(raw: str | bool) -> bool:
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def tensors_digest(tensors: dict[str, torch.Tensor]) -> str:
    """Content digest of an update's tensors (order-stable)."""
    h = hashlib.sha256()
    for key in sorted(tensors):
        h.update(key.encode("utf-8"))
        t = tensors[key].detach().cpu().contiguous().float()
        h.update(tuple(t.shape).__repr__().encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def _whole_vector(tensors: dict[str, torch.Tensor]) -> torch.Tensor:
    """Concatenate every float weight (skip integer BN counters)."""
    parts: list[torch.Tensor] = []
    for key in sorted(tensors):
        if key.endswith("num_batches_tracked"):
            continue
        flat = tensors[key].detach().cpu().float().reshape(-1)
        if flat.numel():
            parts.append(flat)
    if not parts:
        return torch.zeros(1)
    return torch.cat(parts)


def _project(vec: torch.Tensor, *, dim: int = 4096, seed: int = 0xC0FFEE) -> torch.Tensor:
    """Fixed random projection of the whole vector (D7)."""
    n = int(vec.numel())
    if n <= dim:
        return vec
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    # Count-sketch style: hash buckets with signs.
    idx = torch.randint(0, dim, (n,), generator=g)
    signs = torch.randint(0, 2, (n,), generator=g).float() * 2.0 - 1.0
    out = torch.zeros(dim)
    out.scatter_add_(0, idx, vec.float() * signs)
    return out


def projection_vector(tensors: dict[str, torch.Tensor], *, dim: int = 4096) -> torch.Tensor:
    """Fixed count-sketch projection of an update's float tensors (for cross-window anti-copy)."""
    return _project(_whole_vector(tensors), dim=dim)


def cosine_vectors(va: torch.Tensor, vb: torch.Tensor) -> float:
    n = min(va.numel(), vb.numel())
    if n <= 0:
        return 0.0
    va = va[:n]
    vb = vb[:n]
    denom = float(va.norm().item() * vb.norm().item())
    if denom <= 1e-12:
        return 1.0 if float((va - vb).abs().sum().item()) <= 1e-12 else 0.0
    return float(torch.dot(va, vb).item() / denom)


def cosine_similarity(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> float:
    return cosine_vectors(projection_vector(a), projection_vector(b))


def subspace_cosine(vec: torch.Tensor, basis_vecs: list[torch.Tensor]) -> float:
    """Cosine between ``vec`` and its orthogonal projection onto ``span(basis_vecs)`` (V9).

    Catches linear-combination copies (e.g. ``0.5 * u1 + 0.5 * u2``) as well as noisy
    combinations across earlier stalled-round sketches or higher-ranked peers.
    """
    if not basis_vecs:
        return 0.0
    vnorm = float(vec.norm().item())
    if vnorm <= 1e-12:
        return 0.0
    n = int(vec.numel())
    cols: list[torch.Tensor] = []
    for b in basis_vecs:
        if b.numel() < n:
            continue
        col = b[:n].float()
        bnorm = float(col.norm().item())
        if bnorm > 1e-12:
            cols.append(col / bnorm)
    if not cols:
        return 0.0
    # Cap basis dimension well below projection dim so random vectors never saturate the span.
    max_cols = min(len(cols), max(1, n // 16))
    mat = torch.stack(cols[:max_cols], dim=1)  # (n, k)
    q, _ = torch.linalg.qr(mat, mode="reduced")
    coeffs = q.T @ vec.float()
    proj_norm = float(coeffs.norm().item())
    return min(1.0, proj_norm / vnorm)


def filter_registered(
    hotkeys: list[str],
    uid_by_hotkey: dict[str, int] | None,
) -> tuple[list[str], list[str]]:
    """Drop hotkeys that are not on the metagraph when a UID map is present."""
    if uid_by_hotkey is None:
        return list(hotkeys), []
    kept: list[str] = []
    blocked: list[str] = []
    for hk in hotkeys:
        if hk in uid_by_hotkey:
            kept.append(hk)
        else:
            blocked.append(hk)
    return kept, blocked


def filter_one_per_coldkey(
    ranked_hotkeys: list[str],
    *,
    coldkey_by_hotkey: dict[str, str] | None,
    enabled: bool | None = None,
) -> tuple[list[str], list[str]]:
    """Keep the best-ranked hotkey per coldkey (exam-style Sybil cap).

    Hotkeys without a coldkey mapping keep their own key as the coldkey identity
    so unmapped peers still compete one-for-one.
    """
    use = _flag(DT_ONE_PER_COLDKEY) if enabled is None else bool(enabled)
    if not use or not ranked_hotkeys:
        return list(ranked_hotkeys), []
    mapping = {str(k): str(v or "").strip() for k, v in (coldkey_by_hotkey or {}).items()}
    kept: list[str] = []
    blocked: list[str] = []
    seen_cold: set[str] = set()
    for hk in ranked_hotkeys:
        cold = (mapping.get(hk) or "").strip()
        if not cold:
            # Unregistered / unmapped: treat as blocked when a map was supplied (D1).
            if mapping:
                blocked.append(hk)
                continue
            cold = hk
        if cold in seen_cold:
            blocked.append(hk)
            continue
        seen_cold.add(cold)
        kept.append(hk)
    return kept, blocked


def filter_duplicate_updates(
    updates: list[WeightUpdate],
    *,
    score_by_hotkey: dict[str, float],
    cosine_threshold: float | None = None,
    subspace_threshold: float | None = None,
    hotkeys: list[str] | None = None,
    prior_digests: set[str] | None = None,
    prior_projections: list[torch.Tensor] | None = None,
    prior_entries: list[tuple[str, str, torch.Tensor | None]] | None = None,
    prev_round_winners: list[tuple[str, str, torch.Tensor | None]] | None = None,
) -> tuple[list[WeightUpdate], list[str], dict[str, Any]]:
    """Drop near-clone Δs: exact digest, pairwise cosine ≥ threshold, or linear-combination
    subspace cosine ≥ subspace_threshold vs better-scored peers and prior reveals (V9/F3).

    When ``prior_entries`` (``(prior_hotkey, prior_digest, prior_projection)``) is supplied,
    entries belonging to the SAME hotkey are skipped so honest miners continuing to train
    across a stalled round are never flagged as copies of their own earlier work (F3).
    Entries in ``prev_round_winners`` (from ``round - 1``) apply to ALL hotkeys so replaying
    last round's winning delta onto a new round is caught.
    When ``hotkeys`` is provided, each update is keyed by its verified committing hotkey (V1).
    """
    thr = DT_DUP_COSINE if cosine_threshold is None else float(cosine_threshold)
    sub_thr = DT_DUP_SUBSPACE_COSINE if subspace_threshold is None else float(subspace_threshold)
    paired = (
        list(zip(hotkeys, updates, strict=True))
        if hotkeys is not None
        else [(u.manifest.hotkey or "unknown", u) for u in updates]
    )
    ranked = sorted(
        paired,
        key=lambda item: (-float(score_by_hotkey.get(item[0], -1e9)), item[0]),
    )
    kept: list[WeightUpdate] = []
    kept_vecs: list[torch.Tensor] = []
    blocked: list[str] = []
    digests: dict[str, str] = {}
    projections: dict[str, torch.Tensor] = {}
    winners_by_digest: dict[str, str] = {}
    legacy_prior_digests = set(prior_digests or ())
    legacy_prior_vecs = list(prior_projections or ())
    attr_prior = list(prior_entries or ())
    prev_winners = list(prev_round_winners or ())

    for hk, update in ranked:
        digest = tensors_digest(update.tensors)
        digests[hk] = digest
        # Build per-candidate prior sets excluding this miner's own stalled-round entries (F3).
        cand_prior_digests = set(legacy_prior_digests)
        cand_prior_vecs = list(legacy_prior_vecs)
        for p_hk, p_dig, p_vec in attr_prior:
            if p_hk and p_hk == hk:
                continue
            if p_dig:
                cand_prior_digests.add(p_dig)
            if p_vec is not None and p_vec.numel() > 0:
                cand_prior_vecs.append(p_vec)
        # Cross-round winner replay check applies to everyone (including self-replay on new θ).
        for _w_hk, w_dig, w_vec in prev_winners:
            if w_dig:
                cand_prior_digests.add(w_dig)
            if w_vec is not None and w_vec.numel() > 0:
                cand_prior_vecs.append(w_vec)

        if digest in cand_prior_digests or digest in winners_by_digest:
            blocked.append(hk)
            continue
        vec = projection_vector(update.tensors)
        projections[hk] = vec
        dup = False
        for pvec in cand_prior_vecs:
            if cosine_vectors(vec, pvec) >= thr:
                blocked.append(hk)
                dup = True
                break
        if dup:
            continue
        for wvec in kept_vecs:
            if cosine_vectors(vec, wvec) >= thr:
                blocked.append(hk)
                dup = True
                break
        if dup:
            continue
        # V9: Fit candidate against ALL other miners' earlier sketches + accepted peers together.
        basis = cand_prior_vecs + kept_vecs
        if len(basis) >= 2 and subspace_cosine(vec, basis) >= sub_thr:
            blocked.append(hk)
            continue
        winners_by_digest[digest] = hk
        kept.append(update)
        kept_vecs.append(vec)
    return (
        kept,
        blocked,
        {
            "digests": digests,
            "projections": projections,
            "threshold": thr,
            "subspace_threshold": sub_thr,
        },
    )
