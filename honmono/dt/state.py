"""Global checkpoint θ_t on disk."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from honmono.core.lanes import Lane
from honmono.dt.canonical import build_canonical, starter_config, state_dict_cpu
from honmono.dt.constants import GLOBAL_META, GLOBAL_WEIGHTS, MECHANISM_DT


@dataclass(frozen=True, slots=True)
class GlobalState:
    lane: Lane
    round_index: int
    weights: dict[str, torch.Tensor]
    digest: str
    meta: dict[str, Any]

    def load_module(self, *, device: str = "cpu") -> torch.nn.Module:
        import os

        arch = str((self.meta or {}).get("architecture") or "")
        # Honor checkpoint architecture over process default when set.
        prev = os.environ.get("HONMONO_DT_BACKBONE")
        if arch:
            os.environ["HONMONO_DT_BACKBONE"] = arch
        try:
            net = build_canonical(self.lane, device=device)
        finally:
            if prev is None:
                os.environ.pop("HONMONO_DT_BACKBONE", None)
            else:
                os.environ["HONMONO_DT_BACKBONE"] = prev
        missing, unexpected = net.load_state_dict(self.weights, strict=False)
        if unexpected:
            raise ValueError(f"global checkpoint unexpected keys: {unexpected[:8]}")
        # BN running stats / unused heads may be missing after arch upgrades.
        critical = [k for k in missing if "num_batches_tracked" not in k]
        if critical and len(critical) > max(4, len(self.weights) // 50):
            raise ValueError(f"global checkpoint missing keys: {critical[:8]}")
        return net.to(device=device).eval()


def digest_of(weights: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for key in sorted(weights):
        h.update(key.encode("utf-8"))
        tensor = weights[key].detach().cpu().contiguous()
        h.update(tuple(tensor.shape).__repr__().encode("utf-8"))
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def init_global(lane: Lane, dest: Path, *, round_index: int = 0, seed: int = 0) -> GlobalState:
    """Create θ_0 from the canonical backbone (pretrained when configured)."""
    from honmono.dt.canonical import architecture_meta, backbone_name

    torch.manual_seed(seed)
    net = build_canonical(lane, device="cpu")
    weights = state_dict_cpu(net)
    arch = backbone_name()
    meta = {
        "mechanism": MECHANISM_DT,
        "lane": lane.value,
        "round": int(round_index),
        "architecture": arch,
        "config": architecture_meta(lane),
        "seed": int(seed),
    }
    if arch == "starter":
        meta["config"] = starter_config(lane)
    return save_global(dest, lane=lane, round_index=round_index, weights=weights, meta=meta)


def save_global(
    dest: Path,
    *,
    lane: Lane,
    round_index: int,
    weights: dict[str, torch.Tensor],
    meta: dict[str, Any] | None = None,
) -> GlobalState:
    dest.mkdir(parents=True, exist_ok=True)
    clean = {k: v.detach().cpu().float().contiguous() for k, v in weights.items()}
    digest = digest_of(clean)
    payload = dict(meta or {})
    payload.update({
        "mechanism": MECHANISM_DT,
        "lane": lane.value,
        "round": int(round_index),
        "digest": digest,
    })
    save_file(clean, str(dest / GLOBAL_WEIGHTS))
    (dest / GLOBAL_META).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return GlobalState(lane, int(round_index), clean, digest, payload)


def load_global(root: Path) -> GlobalState:
    weights = load_file(str(root / GLOBAL_WEIGHTS))
    meta = json.loads((root / GLOBAL_META).read_text(encoding="utf-8"))
    lane = Lane.parse(str(meta["lane"]))
    # H4: Always compute digest from the actual loaded weights; treat meta["digest"] as a label only
    # so swapping model.safetensors under a valid on-chain pin is always detected.
    digest = digest_of(weights)
    return GlobalState(lane, int(meta.get("round", 0)), weights, digest, meta)
