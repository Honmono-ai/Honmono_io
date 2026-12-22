"""Serving package for the doc_forensic DT backbone."""

from __future__ import annotations

import numpy as np
import torch
from safetensors.torch import load_file

from honmono.backbone.doc_forensic import DocForensicDetector


class DocForensicServing:
    def __init__(self, net: DocForensicDetector, device: str):
        self.net = net
        self.device = device

    def predict(self, batch):
        pixels = torch.from_numpy(np.ascontiguousarray(batch["inputs"])).to(self.device)
        with torch.inference_mode():
            logit, mask = self.net(pixels)
        p_fake = torch.sigmoid(logit.float()).cpu().numpy()
        masks = torch.sigmoid(mask.float())[:, 0].cpu().numpy()
        return [{"p_fake": float(p_fake[i]), "mask": masks[i]} for i in range(len(p_fake))]


def load_model(weights_path, config):
    block = config.get("doc_forensic") or config.get("starter") or {}
    variant = str(block.get("variant") or "convnext_atto")
    torch.set_num_threads(1)
    net = DocForensicDetector(variant=variant, pretrained=False)
    missing, unexpected = net.load_state_dict(load_file(weights_path), strict=False)
    if unexpected:
        raise RuntimeError(f"weights do not match doc_forensic ({unexpected})")
    # Allow missing buffers only
    bad = [k for k in missing if not k.endswith("num_batches_tracked")]
    if bad:
        raise RuntimeError(f"weights missing keys for doc_forensic ({bad[:8]})")
    net = net.to(device="cpu", dtype=torch.float32).eval()
    return DocForensicServing(net, "cpu")
