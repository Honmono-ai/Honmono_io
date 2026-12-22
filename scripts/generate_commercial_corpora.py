#!/usr/bin/env python3
"""Generate commercially clean (CC0 / original) document-forgery corpora for all 3 lanes (D13).

Writes realistic-layout authentic and forged documents + pixel-accurate masks under::

    <root>/commercial/{scan,photo,digital}/authentic/*.jpg|png
    <root>/commercial/{scan,photo,digital}/forged/*.jpg|png
    <root>/commercial/{scan,photo,digital}/masks/*.png

Every page is synthesized programmatically from original templates with zero
third-party non-commercial assets, so models trained on it are 100% clear for
commercial customer serving.
"""

from __future__ import annotations

import argparse
import io
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def _render_base_doc(
    rng: random.Random, lane: str, size: int,
) -> tuple[Image.Image, dict[str, tuple[int, int, int, int]]]:
    """Render an original receipt (scan), ID card (photo), or PDF-style invoice (digital)."""
    if lane == "scan":
        bg = (rng.randint(238, 250), rng.randint(236, 248), rng.randint(228, 242))
    elif lane == "photo":
        bg = (rng.randint(218, 238), rng.randint(226, 244), rng.randint(234, 248))
    else:
        bg = (255, 255, 255)
    img = Image.new("RGB", (size, size), bg)
    draw = ImageDraw.Draw(img)

    # Outer border / header bar
    margin = size // 16
    draw.rectangle(
        (margin, margin, size - margin, size - margin),
        outline=(40, 48, 60),
        width=2,
    )
    header_h = size // 8
    header_color = (28, 52, 82) if lane != "scan" else (50, 50, 52)
    draw.rectangle(
        (margin, margin, size - margin, margin + header_h),
        fill=header_color,
    )
    doc_id = f"HM-{rng.randint(100000, 999999)}"
    title = {
        "scan": f"COMMERCIAL RECEIPT  #{doc_id}",
        "photo": f"IDENTITY CREDENTIAL  #{doc_id}",
        "digital": f"TAX INVOICE / STATEMENT  #{doc_id}",
    }[lane]
    draw.text((margin + 12, margin + header_h // 3), title, fill=(250, 250, 250))

    # Body rows with editable bounding boxes
    fields: dict[str, tuple[int, int, int, int]] = {}
    y = margin + header_h + 24
    row_h = max(24, size // 14)
    labels = [
        ("DATE", f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"),
        ("ACCOUNT", f"AC-{rng.randint(1000, 9999)}-{rng.randint(1000, 9999)}"),
        ("SUBTOTAL", f"${rng.randint(10, 999)}.{rng.randint(0, 99):02d}"),
        ("TAX", f"${rng.randint(1, 99)}.{rng.randint(0, 99):02d}"),
        ("TOTAL", f"${rng.randint(20, 1200)}.{rng.randint(0, 99):02d}"),
        ("STATUS", rng.choice(["PAID", "VERIFIED", "ISSUED", "CLEARED"])),
    ]
    for key, val in labels:
        draw.line((margin + 10, y + row_h - 4, size - margin - 10, y + row_h - 4), fill=(205, 210, 215))
        draw.text((margin + 18, y + 6), f"{key}:", fill=(60, 65, 72))
        vx0 = size // 2 - 20
        vy0 = y + 2
        vx1 = size - margin - 18
        vy1 = y + row_h - 6
        draw.text((vx0 + 6, vy0 + 4), val, fill=(20, 24, 30))
        fields[key] = (vx0, vy0, vx1, vy1)
        y += row_h + 6

    # Signature / stamp block
    sx0, sy0, sx1, sy1 = margin + 20, size - margin - 64, size // 2, size - margin - 16
    draw.rectangle((sx0, sy0, sx1, sy1), outline=(90, 95, 105), width=1)
    draw.text((sx0 + 10, sy0 + 16), f"AUTH CODE {rng.randint(10000, 99999)}", fill=(40, 45, 55))
    fields["AUTH"] = (sx0 + 2, sy0 + 2, sx1 - 2, sy1 - 2)
    return img, fields


def _apply_lane_capture(img: Image.Image, rng: random.Random, lane: str) -> Image.Image:
    """Apply lane-realistic imaging physics (scan noise, photo blur/tilt/JPEG, digital crisp)."""
    arr = np.asarray(img, dtype=np.float32)
    if lane == "scan":
        noise = rng.uniform(2.0, 6.0)
        np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
        arr = np.clip(arr + np_rng.normal(0.0, noise, arr.shape), 0, 255).astype(np.uint8)
        out = Image.fromarray(arr)
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=rng.randint(75, 92))
        return Image.open(buf).convert("RGB")
    if lane == "photo":
        np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
        # Illumination gradient + camera noise + mild blur + JPEG
        h, w, _ = arr.shape
        gx = np.linspace(rng.uniform(0.88, 1.0), rng.uniform(0.95, 1.08), w, dtype=np.float32)[None, :, None]
        arr = np.clip(arr * gx + np_rng.normal(0.0, 4.5, arr.shape), 0, 255).astype(np.uint8)
        out = Image.fromarray(arr).filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.9)))
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=rng.randint(65, 88))
        return Image.open(buf).convert("RGB")
    return img


def _apply_forgery(
    img: Image.Image,
    fields: dict[str, tuple[int, int, int, int]],
    rng: random.Random,
    lane: str,
) -> tuple[Image.Image, Image.Image]:
    """Apply realistic tamper (amount splice, copy-move, or re-compressed patch) + exact mask."""
    out = img.copy()
    mask = Image.new("L", img.size, 0)
    mdraw = ImageDraw.Draw(mask)
    draw = ImageDraw.Draw(out)

    target_key = rng.choice(["TOTAL", "SUBTOTAL", "DATE", "ACCOUNT", "AUTH"])
    x0, y0, x1, y1 = fields[target_key]
    mode = rng.choice(["overwrite", "copy_move", "double_jpeg"])

    if mode == "overwrite":
        # Slightly mismatched whiteout background + altered numbers/text
        patch_bg = (
            rng.randint(245, 255),
            rng.randint(245, 255),
            rng.randint(242, 255),
        )
        draw.rectangle((x0, y0, x1, y1), fill=patch_bg)
        fake_text = (
            f"${rng.randint(5000, 99999)}.00"
            if target_key in {"TOTAL", "SUBTOTAL"}
            else f"MOD-{rng.randint(1000, 9999)}"
        )
        draw.text((x0 + 8, y0 + 5), fake_text, fill=(10, 12, 16))
        mdraw.rectangle((x0, y0, x1, y1), fill=255)
    elif mode == "copy_move":
        src_key = rng.choice([k for k in fields if k != target_key])
        sx0, sy0, sx1, sy1 = fields[src_key]
        pw = min(x1 - x0, sx1 - sx0)
        ph = min(y1 - y0, sy1 - sy0)
        patch = img.crop((sx0, sy0, sx0 + pw, sy0 + ph))
        out.paste(patch, (x0, y0))
        mdraw.rectangle((x0, y0, x0 + pw, y0 + ph), fill=255)
    else:
        # Spliced patch saved at a different JPEG quality (double-compression artifact)
        patch = img.crop((x0, y0, x1, y1))
        pdraw = ImageDraw.Draw(patch)
        pdraw.rectangle((0, 0, x1 - x0, y1 - y0), fill=(252, 252, 250))
        pdraw.text((6, 4), f"${rng.randint(1000, 9999)}.99", fill=(15, 15, 18))
        buf = io.BytesIO()
        patch.save(buf, format="JPEG", quality=45 if lane != "digital" else 60)
        recomp = Image.open(buf).convert("RGB")
        out.paste(recomp, (x0, y0))
        mdraw.rectangle((x0, y0, x1, y1), fill=255)

    return out, mask


def generate(root: Path, *, per_class: int = 64, size: int = 512, seed: int = 2026) -> dict[str, int]:
    """Generate commercially clean corpora for scan, photo, and digital."""
    rng = random.Random(int(seed))
    counts: dict[str, int] = {}
    for lane in ("scan", "photo", "digital"):
        base = root / "commercial" / lane
        auth_dir = base / "authentic"
        forged_dir = base / "forged"
        mask_dir = base / "masks"
        auth_dir.mkdir(parents=True, exist_ok=True)
        forged_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)
        ext = "png" if lane == "digital" else "jpg"
        for idx in range(int(per_class)):
            doc, fields = _render_base_doc(rng, lane, size)
            authentic = _apply_lane_capture(doc, rng, lane)
            authentic.save(auth_dir / f"{lane}_auth_{idx:04d}.{ext}")

            doc_f, fields_f = _render_base_doc(rng, lane, size)
            captured = _apply_lane_capture(doc_f, rng, lane)
            forged, mask = _apply_forgery(captured, fields_f, rng, lane)
            stem = f"{lane}_forged_{idx:04d}"
            forged.save(forged_dir / f"{stem}.{ext}")
            mask.save(mask_dir / f"{stem}.png")
        counts[lane] = int(per_class) * 2
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate commercially clean Honmono corpora (D13)")
    parser.add_argument("--root", type=Path, required=True, help="HONMONO_DATA_ROOT destination")
    parser.add_argument("--per-class", type=int, default=64, help="authentic + forged pairs per lane")
    parser.add_argument("--size", type=int, default=512, help="image side length in px")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    counts = generate(args.root, per_class=args.per_class, size=args.size, seed=args.seed)
    print(f"generated commercially clean corpora under {args.root / 'commercial'}: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
