"""Train a starter document detector.

    python -m honmono.starter.train --lane scan --sources data/ --out submission/scan/model.safetensors
    python -m honmono.starter.scan.train --sources data/ --out submission/scan/model.safetensors

--sources uses the test set factory layout (real/, fake/<family>/, partial/<family>/
with .mask.png sidecars). --testset takes a released competition. Training damages
70% of pages with the same tool the owner uses, genuine and forged alike, and folds
a temperature into the head so the reported probability is calibrated.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

from honmono.core.lanes import Lane
from honmono.media.damage import damage_image, sample_chain
from honmono.media.preprocess import ImagePrep, load_mask, shape_picture, transform_mask
from honmono.starter.common import fit_temperature, gather, model_module, save_weights, split


class Pages(torch.utils.data.Dataset):
    def __init__(self, items, prep: ImagePrep, lane: Lane, damage: float, seed: int):
        self.items, self.prep, self.lane = items, prep, lane
        self.damage, self.seed = damage, seed

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]
        rng = random.Random(self.seed * 1_000_003 + index)
        with Image.open(item.path) as opened:
            img = opened.convert("RGB")
        mask = load_mask(item.mask) if item.mask else None
        if mask is not None and mask.shape != (img.height, img.width):
            mask = None
        if rng.random() < self.damage:
            img, mask = damage_image(img, mask, sample_chain(self.lane, rng))
        pixels = shape_picture(img, self.prep)
        h, w = self.prep.size
        if mask is not None:
            target = transform_mask(mask, self.prep.size, self.prep.fit).astype(np.float32)
        else:
            target = np.full((h, w), float(item.label), dtype=np.float32)
        return torch.from_numpy(pixels), torch.tensor(float(item.label)), torch.from_numpy(target)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--lane", required=True, choices=[lane.value for lane in Lane])
    parser.add_argument("--sources", action="append", default=[])
    parser.add_argument("--testset", action="append", default=[])
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--damage", type=float, default=0.7)
    parser.add_argument("--mask-weight", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    lane = Lane.parse(args.lane)
    torch.manual_seed(args.seed)
    config_path = Path(__file__).resolve().parent / lane.value / "package" / "model_config.yaml"
    config = yaml.safe_load(config_path.read_text("utf-8"))
    prep = ImagePrep.parse(config["preprocessing"])
    train, held = split(gather(lane, args.sources, args.testset), 0.1, args.seed)
    device = "cpu"
    torch.set_num_threads(1)
    net = model_module(lane).Detector(int(config["starter"]["width"])).to(device)
    loader = torch.utils.data.DataLoader(
        Pages(train, prep, lane, args.damage, args.seed),
        batch_size=args.batch, shuffle=True, num_workers=args.workers, drop_last=True)
    optimiser = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, args.lr, total_steps=max(1, args.epochs * len(loader)))
    for epoch in range(args.epochs):
        net.train()
        total = 0.0
        for pixels, labels, masks in loader:
            pixels, labels, masks = pixels.to(device), labels.to(device), masks.to(device)
            logit, mask_logits = net(pixels)
            loss = F.binary_cross_entropy_with_logits(logit, labels)
            loss = loss + args.mask_weight * F.binary_cross_entropy_with_logits(mask_logits[:, 0], masks)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            schedule.step()
            total += float(loss)
        print(f"epoch {epoch + 1}/{args.epochs} loss {total / max(1, len(loader)):.4f}")

    net.eval()
    logits, labels = [], []
    with torch.inference_mode():
        held_loader = torch.utils.data.DataLoader(Pages(held, prep, lane, args.damage, 99),
                                                  batch_size=args.batch)
        for pixels, label, _ in held_loader:
            logits += net(pixels.to(device))[0].float().cpu().tolist()
            labels += [int(v) for v in label.tolist()]
    temperature = fit_temperature(logits, labels)
    with torch.no_grad():
        net.head.weight /= temperature
        net.head.bias /= temperature
    print(f"temperature {temperature:.2f} folded into the head")
    save_weights(net.state_dict(), Path(args.out))
    print(f"saved {args.out}; next: honmono miner check {Path(args.out).parent.parent}")


if __name__ == "__main__":
    main()
