"""Contribution scoring: Score(Δ) = L(θ) − L(θ + β·Δ) on a holdout batch (Templar-style).

Δ is defined as θ_local − θ_global, so θ + β·Δ moves toward the miner weights.
Also reports detection metrics (MCC / false-alarm) for regression gates.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from honmono.dt.constants import (
    DT_CLIP_NORM,
    DT_MAX_BAL_ACC_DROP,
    DT_MAX_FA_INCREASE,
    DT_MIN_SCORE_GAIN,
    DT_SCORE_BETA,
    DT_SCORE_MASK_WEIGHT,
    DT_SCORE_MCC_WEIGHT,
)
from honmono.dt.state import GlobalState
from honmono.dt.update import WeightUpdate
from honmono.scoring.metrics import false_alarm_rate, mcc


@dataclass(frozen=True, slots=True)
class ContributionScore:
    hotkey: str
    score: float
    loss_before: float
    loss_after: float
    mcc_before: float = 0.0
    mcc_after: float = 0.0
    mcc_delta: float = 0.0
    fa_before: float = 0.0
    fa_after: float = 0.0
    loss_score: float = 0.0
    bal_acc_before: float = 0.0
    bal_acc_after: float = 0.0
    dataset_coverage: float = 1.0
    slice_scores: dict[str, float] | None = None

    @property
    def detection_score(self) -> float:
        """MCC improvement — used by golden detection regression gates."""
        return float(self.mcc_delta)


def _clip_delta_for_scoring(
    delta: dict[str, torch.Tensor],
    max_norm: float = DT_CLIP_NORM,
) -> dict[str, torch.Tensor]:
    """Clip delta L2 norm before scoring so enlarging an update cannot inflate its score."""
    import math

    if float(max_norm) <= 0.0:
        return delta
    parts = [
        float(delta[k].detach().cpu().double().pow(2).sum().item())
        for k in sorted(delta)
        if not k.endswith("num_batches_tracked")
    ]
    norm = math.fsum(parts) ** 0.5
    if norm <= float(max_norm) or norm <= 0.0:
        return delta
    scale = float(max_norm) / float(norm)
    return {k: (v.float() * scale).contiguous() for k, v in delta.items()}


def _apply_delta(
    weights: dict[str, torch.Tensor],
    delta: dict[str, torch.Tensor],
    scale: float,
    *,
    clip_norm: float = DT_CLIP_NORM,
) -> dict[str, torch.Tensor]:
    clipped = _clip_delta_for_scoring(delta, max_norm=clip_norm)
    out = {}
    for key, base in weights.items():
        if key not in clipped:
            raise ValueError(f"delta missing key {key}")
        # Never allow miner deltas to tamper with integer BN step counters.
        if key.endswith("num_batches_tracked"):
            out[key] = base.detach().cpu().clone().contiguous()
            continue
        stepped = (base.float() + float(scale) * clipped[key].float()).contiguous()
        # Reject BatchNorm running_var poisoning at both full clipped-step and beta-step.
        if key.endswith("running_var"):
            full_var = base.float() + clipped[key].float()
            if bool((full_var <= 1e-6).any().item()) or bool((stepped <= 1e-6).any().item()):
                raise ValueError(f"unsafe BatchNorm running_var <= 1e-6 in {key}")
        out[key] = stepped
    return out


def _as_uint8(inputs: torch.Tensor) -> torch.Tensor:
    if inputs.dtype == torch.uint8:
        return inputs
    if float(inputs.max()) <= 1.5:
        return (inputs * 255.0).clamp(0, 255).to(torch.uint8)
    return inputs.clamp(0, 255).to(torch.uint8)


def _unpack_batch(
    batch: tuple,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    inputs, labels = batch[0], batch[1]
    mask = batch[2] if len(batch) > 2 else None
    valid = batch[3] if len(batch) > 3 else None
    return inputs, labels, mask, valid


def _bce_loss(net: torch.nn.Module, inputs: torch.Tensor, labels: torch.Tensor) -> float:
    net.eval()
    with torch.no_grad():
        logit, _mask = net(_as_uint8(inputs))
        loss = F.binary_cross_entropy_with_logits(logit.view(-1), labels.view(-1).float())
    return float(loss.item())


def _mask_bce(
    net: torch.nn.Module,
    inputs: torch.Tensor,
    masks: torch.Tensor,
    valid: torch.Tensor,
) -> float | None:
    """Mean mask BCE on pages that ship a true mask. ``None`` if none in the batch."""
    if valid is None or float(valid.sum().item()) <= 0:
        return None
    net.eval()
    with torch.no_grad():
        _logit, pred = net(_as_uint8(inputs))
        pred = pred.float()
        if pred.dim() == 4:
            pred = pred[:, 0]
        target = masks.float()
        if target.dim() == 4:
            target = target[:, 0]
        per = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
        per = per.mean(dim=tuple(range(1, per.dim())))
        picked = per[valid.view(-1) > 0.5]
        if picked.numel() == 0:
            return None
        return float(picked.mean().item())


def predict_probs(
    net: torch.nn.Module,
    batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[list[int], list[float]]:
    """Run ``sigmoid(logits)`` on holdout batches → ``(labels, probs)``."""
    labels: list[int] = []
    probs: list[float] = []
    net.eval()
    with torch.no_grad():
        for batch in batches:
            inputs, labs, _mask_t, _valid = _unpack_batch(batch)
            logit, _mask = net(_as_uint8(inputs))
            p = torch.sigmoid(logit.view(-1))
            labels.extend(int(x) for x in labs.view(-1).tolist())
            probs.extend(float(x) for x in p.tolist())
    return labels, probs


def _load_net(
    global_state: GlobalState,
    weights: dict[str, torch.Tensor],
    device: str,
) -> torch.nn.Module:
    net = global_state.load_module(device=device)
    missing, unexpected = net.load_state_dict(weights, strict=True)
    if missing or unexpected:
        raise ValueError(f"bad weights missing={missing} unexpected={unexpected}")
    return net.to(device).eval()


@dataclass(frozen=True, slots=True)
class ModelMetrics:
    """Single-pass holdout evaluation metrics (V8)."""

    bce_loss: float
    mask_loss: float | None
    mcc: float
    fa_rate: float
    balanced_accuracy: float = 0.0


def _balanced_accuracy(labels: list[int], probs: list[float], threshold: float = 0.5) -> float:
    """0.5 * (TPR + TNR): immune to all-forged or all-authentic threshold gaming."""
    tp = fp = tn = fn = 0
    for y, p in zip(labels, probs):
        pred = 1 if float(p) >= threshold else 0
        if int(y) == 1:
            if pred == 1:
                tp += 1
            else:
                fn += 1
        else:
            if pred == 0:
                tn += 1
            else:
                fp += 1
    pos = tp + fn
    neg = tn + fp
    if pos == 0 and neg == 0:
        return 0.0
    if pos == 0:
        return tn / neg
    if neg == 0:
        return tp / pos
    return 0.5 * (tp / pos + tn / neg)


def _prepare_batches(
    holdout: Iterable[tuple],
    device: str,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]]:
    batches = list(holdout)
    if not batches:
        raise ValueError("holdout is empty")
    out = []
    for batch in batches:
        inputs, labels, mask, valid = _unpack_batch(batch)
        out.append((
            inputs.to(device),
            labels.to(device),
            None if mask is None else mask.to(device),
            None if valid is None else valid.to(device),
        ))
    return out


def _eval_model(
    net: torch.nn.Module,
    device_batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]],
) -> ModelMetrics:
    """Compute BCE loss, mask BCE loss, MCC, and FA rate in a single forward pass (V8)."""
    net.eval()
    total_bce = 0.0
    mask_vals: list[float] = []
    labels_all: list[int] = []
    probs_all: list[float] = []
    with torch.no_grad():
        for inputs, labels, mask, valid in device_batches:
            logit, pred_mask = net(_as_uint8(inputs))
            flat_logit = logit.view(-1)
            flat_labels = labels.view(-1).float()
            loss = F.binary_cross_entropy_with_logits(flat_logit, flat_labels)
            total_bce += float(loss.item())
            p = torch.sigmoid(flat_logit)
            labels_all.extend(int(x) for x in flat_labels.tolist())
            probs_all.extend(float(x) for x in p.tolist())
            if mask is not None and valid is not None and float(valid.sum().item()) > 0:
                pred = pred_mask.float()
                if pred.dim() == 4:
                    pred = pred[:, 0]
                target = mask.float()
                if target.dim() == 4:
                    target = target[:, 0]
                per = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
                per = per.mean(dim=tuple(range(1, per.dim())))
                picked = per[valid.view(-1) > 0.5]
                if picked.numel() > 0:
                    mask_vals.append(float(picked.mean().item()))
    mean_bce = total_bce / len(device_batches)
    mean_mask = (sum(mask_vals) / len(mask_vals)) if mask_vals else None
    if labels_all:
        mcc_val = float(mcc(labels_all, probs_all))
        fa_val = float(false_alarm_rate(labels_all, probs_all))
        bal_val = float(_balanced_accuracy(labels_all, probs_all))
    else:
        mcc_val, fa_val, bal_val = 0.0, 0.0, 0.0
    return ModelMetrics(
        bce_loss=mean_bce,
        mask_loss=mean_mask,
        mcc=mcc_val,
        fa_rate=fa_val,
        balanced_accuracy=bal_val,
    )


def evaluate_parent(
    global_state: GlobalState,
    holdout: Iterable[tuple],
    *,
    device: str = "cpu",
) -> ModelMetrics:
    """Evaluate parent θ once per window and reuse across all miner updates (V8)."""
    from honmono.dt.determinism import pin_determinism

    pin_determinism()
    device_batches = _prepare_batches(holdout, device)
    net = _load_net(global_state, global_state.weights, device)
    return _eval_model(net, device_batches)


def mean_bce_for_weights(
    global_state: GlobalState,
    weights: dict[str, torch.Tensor],
    batches: Iterable[tuple],
    *,
    device: str = "cpu",
) -> float:
    """Loss-only evaluation over batches (V7 PoC)."""
    device_batches = _prepare_batches(batches, device)
    net = _load_net(global_state, weights, device)
    total = 0.0
    net.eval()
    with torch.no_grad():
        for inputs, labels, _mask, _valid in device_batches:
            logit, _pred_mask = net(_as_uint8(inputs))
            loss = F.binary_cross_entropy_with_logits(logit.view(-1), labels.view(-1).float())
            total += float(loss.item())
    return total / len(device_batches)


def score_update_loss_only(
    global_state: GlobalState,
    update: WeightUpdate,
    batches: Iterable[tuple],
    *,
    beta: float = DT_SCORE_BETA,
    device: str = "cpu",
    parent_loss: float | None = None,
) -> float:
    """Pure BCE loss delta ``L(θ) - L(θ + β·Δ)`` without MCC blend/cap (V7 PoC)."""
    from honmono.dt.determinism import pin_determinism

    pin_determinism()
    delta = update.as_delta(global_state)
    device_batches = _prepare_batches(batches, device)
    before = (
        float(parent_loss)
        if parent_loss is not None
        else mean_bce_for_weights(global_state, global_state.weights, device_batches, device=device)
    )
    stepped = _apply_delta(global_state.weights, delta, beta)
    after = mean_bce_for_weights(global_state, stepped, device_batches, device=device)
    diff = before - after
    if diff != diff or diff in (float("inf"), float("-inf")):
        raise ValueError("non-finite poc loss score")
    return float(diff)


def score_update(
    global_state: GlobalState,
    update: WeightUpdate,
    holdout: Iterable[tuple[torch.Tensor, torch.Tensor]],
    *,
    beta: float = DT_SCORE_BETA,
    device: str = "cpu",
    parent_metrics: ModelMetrics | None = None,
    hotkey_override: str | None = None,
    strict_quality: bool = False,
) -> ContributionScore:
    """Positive score means the update reduced holdout loss when stepped with ``beta``.

    Also fills MCC / FA / Balanced-Accuracy detection fields. Primary ``score``
    is blended BCE + MCC + mask, with optional strict false-alarm / balanced-accuracy
    anti-gaming guards.
    """
    return score_update_rich(
        global_state,
        update,
        holdout,
        beta=beta,
        device=device,
        parent_metrics=parent_metrics,
        hotkey_override=hotkey_override,
        strict_quality=strict_quality,
    )


def score_update_rich(
    global_state: GlobalState,
    update: WeightUpdate,
    holdout: Iterable[tuple[torch.Tensor, torch.Tensor]],
    *,
    beta: float = DT_SCORE_BETA,
    device: str = "cpu",
    parent_metrics: ModelMetrics | None = None,
    hotkey_override: str | None = None,
    strict_quality: bool = False,
) -> ContributionScore:
    """Single-pass BCE LossScore + mask + MCC/FA/BalAcc before→after on holdout (V8)."""
    if update.manifest.global_digest and update.manifest.global_digest != global_state.digest:
        raise ValueError(
            f"update global_digest {update.manifest.global_digest[:12]}… does not match "
            f"checkpoint {global_state.digest[:12]}…"
        )
    from honmono.dt.determinism import pin_determinism

    pin_determinism()
    delta = update.as_delta(global_state)
    device_batches = _prepare_batches(holdout, device)

    if parent_metrics is None:
        parent_net = _load_net(global_state, global_state.weights, device)
        parent_metrics = _eval_model(parent_net, device_batches)

    stepped = _apply_delta(global_state.weights, delta, beta)
    stepped_net = _load_net(global_state, stepped, device)
    after_metrics = _eval_model(stepped_net, device_batches)

    before = parent_metrics.bce_loss
    after = after_metrics.bce_loss
    mcc_b, fa_b = parent_metrics.mcc, parent_metrics.fa_rate
    mcc_a, fa_a = after_metrics.mcc, after_metrics.fa_rate
    bal_b, bal_a = parent_metrics.balanced_accuracy, after_metrics.balanced_accuracy
    loss_score = before - after
    mcc_delta = mcc_a - mcc_b
    fa_delta = fa_a - fa_b
    bal_delta = bal_a - bal_b
    mask_score = 0.0
    if parent_metrics.mask_loss is not None and after_metrics.mask_loss is not None:
        mask_score = float(parent_metrics.mask_loss) - float(after_metrics.mask_loss)
    # Align payout with product quality: BCE improvement + MCC blend + mask term.
    # MCC regression zeros a positive LossScore so paid merges cannot quietly
    # degrade detection while still looking good on BCE.
    blended = (
        float(loss_score)
        + float(DT_SCORE_MCC_WEIGHT) * float(mcc_delta)
        + float(DT_SCORE_MASK_WEIGHT) * float(mask_score)
    )
    if float(mcc_delta) < -1e-9 and float(loss_score) > 0.0:
        blended = min(blended, 0.0)
    if strict_quality and blended > 0.0:
        # Anti-gaming guards: prevent false-alarm spikes, balanced-accuracy drops,
        # and negligible random noise fluctuations from winning rewards.
        if float(fa_delta) > float(DT_MAX_FA_INCREASE):
            blended = 0.0
        elif float(bal_delta) < -float(DT_MAX_BAL_ACC_DROP):
            blended = 0.0
        elif float(blended) < float(DT_MIN_SCORE_GAIN):
            blended = 0.0
    for name, value in (
        ("score", blended),
        ("loss_before", before),
        ("loss_after", after),
        ("mcc_before", mcc_b),
        ("mcc_after", mcc_a),
    ):
        if value != value or value in (float("inf"), float("-inf")):  # NaN/Inf
            raise ValueError(f"non-finite {name}")
    hk = str(hotkey_override) if hotkey_override else (update.manifest.hotkey or "unknown")
    return ContributionScore(
        hotkey=hk,
        score=blended,
        loss_before=before,
        loss_after=after,
        mcc_before=mcc_b,
        mcc_after=mcc_a,
        mcc_delta=mcc_delta,
        fa_before=fa_b,
        fa_after=fa_a,
        loss_score=loss_score,
        bal_acc_before=bal_b,
        bal_acc_after=bal_a,
    )


def evaluate_parent_slices(
    global_state: GlobalState,
    holdout_slices: dict[str, Iterable[tuple]],
    *,
    device: str = "cpu",
) -> dict[str, ModelMetrics]:
    """Evaluate parent θ once per dataset slice and reuse across all miners."""
    from honmono.dt.determinism import pin_determinism

    pin_determinism()
    net = _load_net(global_state, global_state.weights, device)
    out: dict[str, ModelMetrics] = {}
    for ds_name in sorted(holdout_slices):
        batches = _prepare_batches(holdout_slices[ds_name], device)
        out[ds_name] = _eval_model(net, batches)
    return out


def score_update_per_dataset(
    global_state: GlobalState,
    update: WeightUpdate,
    holdout_slices: dict[str, Iterable[tuple]],
    *,
    beta: float = DT_SCORE_BETA,
    device: str = "cpu",
    parent_slices: dict[str, ModelMetrics] | None = None,
    hotkey_override: str | None = None,
    require_all_slices: bool = True,
    strict_quality: bool = True,
) -> ContributionScore:
    """Score an update independently on every dataset slice using Harmonic Mean.

    When ``require_all_slices`` is True, the miner MUST achieve a strictly
    positive improvement (without FA spike or Balanced Accuracy regression) on
    EVERY dataset slice in the lane; as soon as any slice fails, remaining
    slices are skipped (short-circuit) and the miner's overall score is 0.0.
    Harmonic Mean across slices ensures barely touching secondary datasets
    while overfitting one dataset yields near-zero score.
    """
    if not holdout_slices:
        raise ValueError("holdout_slices is empty")
    if update.manifest.global_digest and update.manifest.global_digest != global_state.digest:
        raise ValueError(
            f"update global_digest {update.manifest.global_digest[:12]}… does not match "
            f"checkpoint {global_state.digest[:12]}…"
        )
    from honmono.dt.determinism import pin_determinism

    pin_determinism()
    delta = update.as_delta(global_state)
    slice_names = sorted(holdout_slices)
    prepared = {name: _prepare_batches(holdout_slices[name], device) for name in slice_names}

    parent_map = dict(parent_slices or {})
    if any(name not in parent_map for name in slice_names):
        parent_net = _load_net(global_state, global_state.weights, device)
        for name in slice_names:
            if name not in parent_map:
                parent_map[name] = _eval_model(parent_net, prepared[name])

    stepped = _apply_delta(global_state.weights, delta, beta)
    stepped_net = _load_net(global_state, stepped, device)

    slice_scores: dict[str, float] = {}
    befores: list[float] = []
    afters: list[float] = []
    mcc_bs: list[float] = []
    mcc_as: list[float] = []
    fa_bs: list[float] = []
    fa_as: list[float] = []
    bal_bs: list[float] = []
    bal_as: list[float] = []
    loss_scores: list[float] = []
    passed = 0
    failed_any = False

    for name in slice_names:
        pm = parent_map[name]
        am = _eval_model(stepped_net, prepared[name])
        loss_score = float(pm.bce_loss) - float(am.bce_loss)
        mcc_delta = float(am.mcc) - float(pm.mcc)
        fa_delta = float(am.fa_rate) - float(pm.fa_rate)
        bal_delta = float(am.balanced_accuracy) - float(pm.balanced_accuracy)
        mask_score = 0.0
        if pm.mask_loss is not None and am.mask_loss is not None:
            mask_score = float(pm.mask_loss) - float(am.mask_loss)
        blended = (
            float(loss_score)
            + float(DT_SCORE_MCC_WEIGHT) * float(mcc_delta)
            + float(DT_SCORE_MASK_WEIGHT) * float(mask_score)
        )
        if float(mcc_delta) < -1e-9 and float(loss_score) > 0.0:
            blended = min(blended, 0.0)
        if strict_quality and blended > 0.0:
            if float(fa_delta) > float(DT_MAX_FA_INCREASE):
                blended = 0.0
            elif float(bal_delta) < -float(DT_MAX_BAL_ACC_DROP):
                blended = 0.0
        for metric_name, value in (
            ("score", blended),
            ("loss_before", pm.bce_loss),
            ("loss_after", am.bce_loss),
        ):
            if value != value or value in (float("inf"), float("-inf")):
                raise ValueError(f"non-finite {metric_name} on slice {name}")
        slice_scores[name] = blended
        befores.append(float(pm.bce_loss))
        afters.append(float(am.bce_loss))
        mcc_bs.append(float(pm.mcc))
        mcc_as.append(float(am.mcc))
        fa_bs.append(float(pm.fa_rate))
        fa_as.append(float(am.fa_rate))
        bal_bs.append(float(pm.balanced_accuracy))
        bal_as.append(float(am.balanced_accuracy))
        loss_scores.append(float(loss_score))
        if blended > 0.0 and loss_score > 0.0:
            passed += 1
        elif require_all_slices:
            failed_any = True
            break

    n_eval = max(1, len(befores))
    coverage = float(passed) / float(len(slice_names))
    if require_all_slices and (failed_any or passed < len(slice_names)):
        final_score = 0.0
    elif passed == len(slice_names) and all(v > 0.0 for v in slice_scores.values()):
        # Harmonic mean across all slices: penalizes lopsided single-dataset gaming harshly.
        inv_sum = sum(1.0 / max(1e-12, float(v)) for v in slice_scores.values())
        final_score = float(len(slice_names)) / inv_sum if inv_sum > 0.0 else 0.0
        if strict_quality and final_score < float(DT_MIN_SCORE_GAIN):
            final_score = 0.0
    else:
        mean_slice = sum(slice_scores.values()) / float(len(slice_names))
        final_score = mean_slice * (coverage ** 2) if coverage < 1.0 else mean_slice

    hk = str(hotkey_override) if hotkey_override else (update.manifest.hotkey or "unknown")
    return ContributionScore(
        hotkey=hk,
        score=float(final_score),
        loss_before=sum(befores) / n_eval,
        loss_after=sum(afters) / n_eval,
        mcc_before=sum(mcc_bs) / n_eval,
        mcc_after=sum(mcc_as) / n_eval,
        mcc_delta=(sum(mcc_as) - sum(mcc_bs)) / n_eval,
        fa_before=sum(fa_bs) / n_eval,
        fa_after=sum(fa_as) / n_eval,
        loss_score=sum(loss_scores) / n_eval,
        bal_acc_before=sum(bal_bs) / n_eval,
        bal_acc_after=sum(bal_as) / n_eval,
        dataset_coverage=coverage,
        slice_scores=slice_scores,
    )
