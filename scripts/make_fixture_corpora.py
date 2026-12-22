#!/usr/bin/env python3
"""Write tiny real-layout corpora under HONMONO_DATA_ROOT for pipeline tests."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw


def _page(path: Path, *, forged: bool, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (256, 256), (240, 240, 235) if not forged else (235, 230, 230))
    draw = ImageDraw.Draw(img)
    draw.rectangle((20, 20, 236, 60), outline=(30, 30, 30), width=2)
    draw.text((28, 28), f"DOC-{seed}", fill=(20, 20, 20))
    if forged:
        draw.rectangle((40, 100, 180, 140), fill=(20, 80, 180))
        draw.text((48, 110), "TAMPER", fill=(255, 255, 255))
    img.save(path)


def _mask(path: Path, on: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (256, 256), 255 if on else 0).save(path)


def build(root: Path) -> None:
    # RTM
    rtm = root / "rtm"
    for i, forged in enumerate((False, True, True, False)):
        stem = f"rtm_{i}"
        _page(rtm / "JPEGImages" / f"{stem}.jpg", forged=forged, seed=i)
        if forged:
            _mask(rtm / "SegmentationClass" / f"{stem}.png", True)
    (rtm / "train.txt").write_text("\n".join(f"rtm_{i}" for i in range(4)) + "\n", encoding="utf-8")
    (rtm / "test.txt").write_text("rtm_1\n", encoding="utf-8")

    # T-SROIE banking
    ts = root / "t_sroie"
    _page(ts / "authentic" / "receipt_ok.jpg", forged=False, seed=10)
    _page(ts / "tampered" / "receipt_bad.jpg", forged=True, seed=11)

    # FantasyID
    fid = root / "fantasyid"
    _page(fid / "train" / "bonafide" / "id_ok.png", forged=False, seed=20)
    _page(fid / "train" / "attack" / "face_swap" / "id_bad.png", forged=True, seed=21)

    # IC13
    ic = root / "tampered_ic13"
    _page(ic / "authentic" / "scene_ok.jpg", forged=False, seed=40)
    _page(ic / "tampered" / "scene_bad.jpg", forged=True, seed=41)

    # OSTF holdout-ish
    ostf = root / "ostf"
    _page(ostf / "cross_ok.jpg", forged=False, seed=50)
    _page(ostf / "cross_bad.jpg", forged=True, seed=51)
    _mask(ostf / "masks" / "cross_bad.png", True)

    # Owner-sealed holdout trees (validators only; not miner train shards)
    for lane_name, prefix in (("scan", 60), ("photo", 70), ("digital", 80)):
        h = root / "holdout" / lane_name
        _page(h / "authentic" / f"{lane_name}_ok.jpg", forged=False, seed=prefix)
        _page(h / "forged" / f"{lane_name}_bad.jpg", forged=True, seed=prefix + 1)
        _mask(h / "forged" / f"{lane_name}_bad_mask.png", True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/tmp/honmono-corpora"))
    args = parser.parse_args()
    build(args.root)
    print(f"wrote fixture corpora under {args.root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
