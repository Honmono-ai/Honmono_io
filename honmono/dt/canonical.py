"""Load the Honmono-owned canonical detector for a lane."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import yaml

from honmono.core.lanes import Lane
from honmono.dt.constants import DT_BACKBONE, DT_DOC_PRETRAINED, DT_DOC_VARIANT
from honmono.starter.common import model_module


def starter_config(lane: Lane) -> dict[str, Any]:
    path = (
        Path(__file__).resolve().parents[1]
        / "starter"
        / lane.value
        / "package"
        / "model_config.yaml"
    )
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def backbone_name() -> str:
    import os

    # Re-read env so checkpoints can pin architecture per load.
    name = (os.environ.get("HONMONO_DT_BACKBONE") or DT_BACKBONE or "doc_forensic").strip().lower()
    if name in {"adcd", "adcd_net", "adcd-net"}:
        # Full ADCD-Net needs DocRes + vendor weights; use doc_forensic stand-in.
        return "doc_forensic"
    if name in {"doc_forensic", "doc-forensic", "convnext"}:
        return "doc_forensic"
    return "starter"


def build_canonical(lane: Lane, *, device: str = "cpu") -> torch.nn.Module:
    """Build the locked architecture for ``lane`` (DT weight-sharing contract)."""
    lane = Lane.parse(lane)
    kind = backbone_name()
    if kind == "doc_forensic":
        from honmono.backbone.doc_forensic import build_doc_forensic

        pretrained = DT_DOC_PRETRAINED in {"1", "true", "yes", "on"}
        return build_doc_forensic(
            device=device, variant=DT_DOC_VARIANT, pretrained=pretrained,
        )
    config = starter_config(lane)
    width = int((config.get("starter") or {}).get("width", 32))
    net = model_module(lane).Detector(width)
    return net.to(device=device, dtype=torch.float32)


def architecture_meta(lane: Lane) -> dict[str, Any]:
    kind = backbone_name()
    if kind == "doc_forensic":
        return {
            "architecture": "doc_forensic",
            "variant": DT_DOC_VARIANT,
            "pretrained": DT_DOC_PRETRAINED in {"1", "true", "yes", "on"},
            "lane": Lane.parse(lane).value,
        }
    config = starter_config(lane)
    return {
        "architecture": "starter",
        "width": int((config.get("starter") or {}).get("width", 32)),
        "lane": Lane.parse(lane).value,
    }


def state_dict_cpu(net: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().float().contiguous() for k, v in net.state_dict().items()}
