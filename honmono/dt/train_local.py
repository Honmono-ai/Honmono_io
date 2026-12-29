"""Local miner step: train from θ_t on CPU (or CUDA) and emit a delta update."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn.functional as F

from honmono.core.lanes import Lane
from honmono.dt.canonical import state_dict_cpu
from honmono.dt.constants import DT_DEVICE, DT_SCORE_MASK_WEIGHT
from honmono.dt.state import GlobalState
from honmono.dt.update import WeightUpdate, save_delta_update


def resolve_device(requested: str | None = None) -> str:
    choice = (requested or DT_DEVICE or "cpu").lower()
    if choice.startswith("cuda") and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def train_local(
    global_state: GlobalState,
    batches: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    out: Path,
    hotkey: str,
    steps: int = 20,
    lr: float = 1e-3,
    device: str | None = None,
    start_weights: dict[str, torch.Tensor] | None = None,
    datasets: Sequence[str] | None = None,
    dataset_counts: dict[str, int] | None = None,
    dataset_fingerprints: dict[str, str] | None = None,
    prior_steps: int = 0,
    prior_effective_samples: int = 0,
) -> WeightUpdate:
    """Few SGD steps on holdout-style (inputs uint8 NCHW, labels float). CPU-first."""
    if not batches:
        raise ValueError("no training batches")
    dev = resolve_device(device)
    net = global_state.load_module(device=dev)
    if start_weights:
        missing, unexpected = net.load_state_dict(start_weights, strict=False)
        if unexpected:
            raise ValueError(f"local train checkpoint unexpected keys: {unexpected[:8]}")
        del missing
    net.train()
    opt = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9)

    mask_weight = float(DT_SCORE_MASK_WEIGHT)
    samples_seen = int(prior_effective_samples)
    for step in range(int(steps)):
        batch = batches[step % len(batches)]
        inputs, labels = batch[0], batch[1]
        samples_seen += int(labels.numel())
        inputs = inputs.to(dev)
        labels = labels.to(dev)
        # Starter expects uint8-like 0..255
        if inputs.dtype != torch.uint8:
            if inputs.max() <= 1.5:
                inputs = (inputs * 255.0).clamp(0, 255).to(torch.uint8)
            else:
                inputs = inputs.clamp(0, 255).to(torch.uint8)
        opt.zero_grad(set_to_none=True)
        logit, pred_mask = net(inputs)
        loss = F.binary_cross_entropy_with_logits(logit.view(-1), labels.view(-1))
        if len(batch) > 2 and mask_weight > 0:
            target = batch[2].to(dev).float()
            valid = batch[3].to(dev).float() if len(batch) > 3 else None
            pred = pred_mask.float()
            if pred.dim() == 4:
                pred = pred[:, 0]
            if target.dim() == 4:
                target = target[:, 0]
            per = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
            per = per.mean(dim=tuple(range(1, per.dim())))
            picked = per[valid.view(-1) > 0.5] if valid is not None else per
            if picked.numel():
                loss = loss + mask_weight * picked.mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)
        opt.step()

    local = state_dict_cpu(net)
    return save_delta_update(
        out,
        global_state=global_state,
        local=local,
        hotkey=hotkey,
        datasets=datasets,
        dataset_counts=dataset_counts,
        dataset_fingerprints=dataset_fingerprints,
        train_steps=int(prior_steps) + int(steps),
        effective_samples=samples_seen,
    )


def synthetic_batches(
    lane: Lane,
    *,
    n: int = 4,
    batch: int = 2,
    size: int = 64,
    seed: int = 0,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Tiny random pages for offline CPU tests (not real documents)."""
    del lane  # architecture-agnostic tensors
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        pixels = torch.randint(0, 256, (batch, 3, size, size), generator=g, dtype=torch.uint8)
        labels = torch.randint(0, 2, (batch,), generator=g).float()
        out.append((pixels, labels))
    return out
