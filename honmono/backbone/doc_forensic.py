"""Multi-domain document forgery detector (ADCD-inspired, CPU-friendly).

Uses a timm ConvNeXt backbone + fixed high-pass residual stem (forensic cue)
and dual heads: page-level forge logit + spatial edit mask. Suitable for
banking / academic / scan / photo pages under DT weight sharing.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
HIGHPASS = (
    ((0.0, 0.0, 0.0), (0.0, 1.0, -1.0), (0.0, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0)),
    ((-1.0, 2.0, -1.0), (2.0, -4.0, 2.0), (-1.0, 2.0, -1.0)),
)

# Small variants keep miner/validator CPU loops tractable.
DEFAULT_VARIANT = "convnext_atto"


class DocForensicDetector(nn.Module):
    """Canonical multi-domain detector used when ``HONMONO_DT_BACKBONE=doc_forensic``."""

    architecture = "doc_forensic"

    def __init__(self, variant: str = DEFAULT_VARIANT, pretrained: bool = False):
        super().__init__()
        import timm

        self.variant = variant
        self.backbone = timm.create_model(
            variant,
            pretrained=bool(pretrained),
            features_only=True,
            out_indices=(1, 2, 3),
            in_chans=6,  # RGB + 3 high-pass residual maps
        )
        channels = self.backbone.feature_info.channels()
        c1, c2, c3 = int(channels[0]), int(channels[1]), int(channels[2])
        self.head = nn.Linear(c3, 1)
        self.mask_head = nn.Sequential(
            nn.Conv2d(c2 + c1, c1, 3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1, 1, 1),
        )
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)
        kernels = torch.tensor(HIGHPASS, dtype=torch.float32).view(3, 1, 3, 3)
        self.register_buffer("highpass", kernels, persistent=False)

    def forward(self, pixels: torch.Tensor, structure: Any = None):
        del structure  # reserved for validator page vectors
        dtype = self.head.weight.dtype
        colour = pixels.to(dtype) / 255.0
        grey = colour.mean(dim=1, keepdim=True)
        residual = F.conv2d(grey.float(), self.highpass, padding=1)
        scale = residual.abs().mean(dim=(2, 3), keepdim=True).clamp(min=1e-3)
        residual = (residual / scale).to(dtype)
        x = torch.cat([(colour - self.mean.to(dtype)) / self.std.to(dtype), residual], dim=1)
        feats = self.backbone(x)
        f1, f2, f3 = feats[0], feats[1], feats[2]
        logit = self.head(f3.mean(dim=(2, 3))).squeeze(1)
        up = F.interpolate(f2, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        mask = self.mask_head(torch.cat([up, f1], dim=1))
        mask = F.interpolate(mask, size=pixels.shape[-2:], mode="bilinear", align_corners=False)
        return logit, mask


def build_doc_forensic(
    *,
    device: str = "cpu",
    variant: str | None = None,
    pretrained: bool = False,
) -> DocForensicDetector:
    from honmono.dt.constants import DT_DOC_VARIANT

    name = variant or DT_DOC_VARIANT or DEFAULT_VARIANT
    net = DocForensicDetector(variant=name, pretrained=pretrained)
    return net.to(device=device, dtype=torch.float32)
