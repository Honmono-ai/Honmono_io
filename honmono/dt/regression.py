"""Holdout regression gate before publishing θ_{t+1} to serving."""

from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn.functional as F

from honmono.dt.state import GlobalState
from honmono.scoring.metrics import confusion, mcc


def check_regression(parent_mcc: float, next_mcc: float, eps: float) -> bool:
    """Return True if it is OK to publish ``next`` (not significantly worse than parent)."""
    import math

    if not math.isfinite(float(parent_mcc)) or not math.isfinite(float(next_mcc)):
        return False
    return float(next_mcc) >= float(parent_mcc) - float(eps)


def _as_uint8(inputs: torch.Tensor) -> torch.Tensor:
    if inputs.dtype == torch.uint8:
        return inputs
    if float(inputs.max()) <= 1.5:
        return (inputs * 255.0).clamp(0, 255).to(torch.uint8)
    return inputs.clamp(0, 255).to(torch.uint8)


def holdout_metrics(
    global_state: GlobalState,
    batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
    device: str = "cpu",
) -> tuple[float, float | None]:
    """Return ``(mcc, accuracy)`` of the global detector on holdout batches (fake = positive)."""
    net = global_state.load_module(device=device)
    net.eval()
    labels: list[int] = []
    probs: list[float] = []
    with torch.no_grad():
        for batch in batches:
            inputs, y = batch[0], batch[1]
            inputs = _as_uint8(inputs.to(device))
            logit, _mask = net(inputs)
            p = torch.sigmoid(logit.view(-1)).detach().cpu()
            if not torch.isfinite(p).all():
                return float("nan"), None
            for i in range(p.numel()):
                probs.append(float(p[i].item()))
                labels.append(int(y.view(-1)[i].item()))
    if not labels:
        return 0.0, None
    value = float(mcc(labels, probs))
    tp, fp, tn, fn = confusion(labels, probs)
    total = tp + fp + tn + fn
    acc = (tp + tn) / total if total > 0 else None
    return (value if value == value else float("nan")), (round(float(acc), 6) if acc is not None else None)


def holdout_mcc(
    global_state: GlobalState,
    batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
    device: str = "cpu",
) -> float:
    """MCC of the global detector on holdout batches (fake = positive class)."""
    value, _acc = holdout_metrics(global_state, batches, device=device)
    return value


def holdout_loss(
    global_state: GlobalState,
    batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
    device: str = "cpu",
) -> float:
    """Mean BCE on holdout (used by golden tests alongside MCC)."""
    net = global_state.load_module(device=device)
    net.eval()
    batch_list = list(batches)
    if not batch_list:
        return 0.0
    total = 0.0
    with torch.no_grad():
        for batch in batch_list:
            inputs, labels = batch[0], batch[1]
            inputs = _as_uint8(inputs.to(device))
            labels = labels.to(device).view(-1).float()
            logit, _mask = net(inputs)
            total += float(F.binary_cross_entropy_with_logits(logit.view(-1), labels).item())
    return total / len(batch_list)
