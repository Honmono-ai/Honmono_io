"""CI path for the shipping doc_forensic backbone (D11/D16)."""

from __future__ import annotations

import os

import pytest
import torch

from honmono.core.lanes import Lane


def test_doc_forensic_builds_and_forwards():
    pytest.importorskip("timm")
    os.environ["HONMONO_DT_BACKBONE"] = "doc_forensic"
    from honmono.dt.canonical import backbone_name, build_canonical

    assert backbone_name() == "doc_forensic"
    net = build_canonical(Lane.SCAN, device="cpu")
    pixels = torch.randint(0, 256, (2, 3, 64, 64), dtype=torch.uint8)
    logit, mask = net(pixels)
    assert tuple(logit.shape) == (2,)
    assert mask.shape[-2:] == (64, 64)


def test_doc_forensic_meta_records_pretrained_flag():
    pytest.importorskip("timm")
    os.environ["HONMONO_DT_BACKBONE"] = "doc_forensic"
    from honmono.dt.canonical import architecture_meta

    meta = architecture_meta(Lane.SCAN)
    assert meta["architecture"] == "doc_forensic"
    assert "pretrained" in meta
