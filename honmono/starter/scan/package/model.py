"""Honmono starter document detector.

A small residual CNN with a fixed high-pass front end. Text splices, pasted
amounts and swapped portraits are often invisible in ordinary colour and
visible in the noise residual. That is why document-forgery models such as
DTD use a frequency head and TruFor uses a noise fingerprint. The three
kernels here are fixed 3x3 high-pass filters, so the starter stays small
and fast enough for the lane time limit. Two heads: one logit for "is this
page forged", and a mask of the edited region.

Interface (see docs/package_spec.md):
    load_model(weights_path, config) -> detector
    detector.predict(batch) -> [{"p_fake": float, "mask": HxW array}, ...]
batch["inputs"] is uint8 [B, 3, H, W] (scale: uint8, layout: nchw).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

# Fixed forensic residuals. Not trained, and not stored in the weight file.
HIGHPASS = (
    ((0.0, 0.0, 0.0), (0.0, 1.0, -1.0), (0.0, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0)),
    ((-1.0, 2.0, -1.0), (2.0, -4.0, 2.0), (-1.0, 2.0, -1.0)),
)


def conv(cin, cout, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.body = nn.Sequential(conv(cin, cout, stride), conv(cout, cout))
        self.skip = nn.Identity() if cin == cout and stride == 1 else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        return F.relu(self.body(x) + self.skip(x))


class Detector(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        w = width
        # 3 colour channels plus 3 high-pass maps.
        self.stem = conv(6, w, stride=2)
        self.s1 = Block(w, w, 1)
        self.s2 = Block(w, 2 * w, 2)
        self.s3 = Block(2 * w, 4 * w, 2)
        self.s4 = Block(4 * w, 8 * w, 2)
        self.head = nn.Linear(8 * w, 1)
        # Zero so an untrained starter ignores the structure vector until it is fit.
        self.struct = nn.Linear(16, 1)
        nn.init.zeros_(self.struct.weight)
        nn.init.zeros_(self.struct.bias)
        self.mask_head = nn.Sequential(conv(4 * w + 2 * w, 2 * w), nn.Conv2d(2 * w, 1, 1))
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)
        kernels = torch.tensor(HIGHPASS, dtype=torch.float32).view(3, 1, 3, 3)
        self.register_buffer("highpass", kernels, persistent=False)

    def forward(self, pixels, structure=None):
        """uint8 [B, 3, H, W] -> (logit [B], mask logits [B, 1, H, W]).

        ``structure`` is the validator's 16-number page vector, shape [B, 16].
        """
        dtype = self.head.weight.dtype
        colour = pixels.to(dtype) / 255.0
        grey = colour.mean(dim=1, keepdim=True)
        residual = F.conv2d(grey.float(), self.highpass, padding=1)
        scale = residual.abs().mean(dim=(2, 3), keepdim=True).clamp(min=1e-3)
        residual = (residual / scale).to(dtype)
        x = torch.cat([(colour - self.mean.to(dtype)) / self.std.to(dtype), residual], dim=1)
        f1 = self.s1(self.stem(x))
        f2 = self.s2(f1)
        f3 = self.s3(f2)
        f4 = self.s4(f3)
        logit = self.head(f4.mean(dim=(2, 3))).squeeze(1)
        if structure is not None:
            if structure.ndim == 1:
                structure = structure.unsqueeze(0)
            logit = logit + self.struct(structure.to(dtype=logit.dtype)).squeeze(-1)
        up = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        mask = self.mask_head(torch.cat([up, f2], dim=1))
        mask = F.interpolate(mask, size=pixels.shape[-2:], mode="bilinear", align_corners=False)
        return logit, mask


class StarterDocumentDetector:
    def __init__(self, net, device):
        self.net = net
        self.device = device

    def predict(self, batch):
        pixels = torch.from_numpy(np.ascontiguousarray(batch["inputs"])).to(self.device)
        structure = batch.get("structure")
        if structure is not None:
            structure = torch.from_numpy(
                np.ascontiguousarray(structure, dtype=np.float32)).to(self.device)
        with torch.inference_mode():
            logit, mask = self.net(pixels, structure)
        p_fake = torch.sigmoid(logit.float()).cpu().numpy()
        masks = torch.sigmoid(mask.float())[:, 0].cpu().numpy()
        return [{"p_fake": float(p_fake[i]), "mask": masks[i]} for i in range(len(p_fake))]


def load_model(weights_path, config):
    width = int((config.get("starter") or {}).get("width", 32))
    torch.set_num_threads(1)
    net = Detector(width)
    missing, unexpected = net.load_state_dict(load_file(weights_path), strict=False)
    bad = [key for key in missing if not key.startswith("struct.")]
    if bad or unexpected:
        raise RuntimeError(f"weights do not match the starter ({bad or unexpected})")
    net = net.to(device="cpu", dtype=torch.float32).eval()
    return StarterDocumentDetector(net, "cpu")
