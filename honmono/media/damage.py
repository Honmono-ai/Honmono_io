"""The damage tool: what happens to a document before a detector sees it.

The same code builds test sets and is shipped to miners so they can train
for it. Fixed parameters are not the defence. Each competition draws chains
from wide ranges with a secret seed, and genuine pages and forgeries are
damaged by the same draw, so "looks compressed" is not a shortcut for "fake".

Every op carries the answer mask through geometric changes. Transmission
damage (JPEG, glare, a screenshot bar) does not move the edited region
except when the page itself is resized, cropped, skewed or framed.
"""

from __future__ import annotations

import io
import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from honmono.core.lanes import Lane


@dataclass(frozen=True, slots=True)
class Op:
    name: str
    params: dict[str, Any] = field(default_factory=dict)

    def tag(self) -> str:
        if not self.params:
            return self.name
        inner = ",".join(f"{k}={v}" for k, v in sorted(self.params.items()))
        return f"{self.name}:{inner}"


# --------------------------------------------------------------------------- image ops

Picture = tuple[Image.Image, np.ndarray | None]


def _mask_image(mask: np.ndarray) -> Image.Image:
    return Image.fromarray(mask.astype(np.uint8) * 255, mode="L")


def _mask_array(picture: Image.Image) -> np.ndarray:
    return np.asarray(picture.convert("L"), dtype=np.uint8) > 127


def _encode(img: Image.Image, fmt: str, **kwargs: Any) -> Image.Image:
    buffer = io.BytesIO()
    img.save(buffer, format=fmt, **kwargs)
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return decoded.convert("RGB")


def img_jpeg(p: Picture, quality: int, **_: Any) -> Picture:
    return _encode(p[0], "JPEG", quality=quality, subsampling=2), p[1]


def img_webp(p: Picture, quality: int, **_: Any) -> Picture:
    return _encode(p[0], "WEBP", quality=quality), p[1]


def img_resize(p: Picture, scale: float, **_: Any) -> Picture:
    img, mask = p
    size = (max(16, round(img.width * scale)), max(16, round(img.height * scale)))
    resized_mask = None if mask is None else _mask_array(
        _mask_image(mask).resize(size, Image.Resampling.NEAREST))
    return img.resize(size, Image.Resampling.BILINEAR), resized_mask


def img_crop(p: Picture, keep: float, x: float, y: float, **_: Any) -> Picture:
    img, mask = p
    w, h = max(16, round(img.width * keep)), max(16, round(img.height * keep))
    left, top = round((img.width - w) * x), round((img.height - h) * y)
    box = (left, top, left + w, top + h)
    return img.crop(box), None if mask is None else mask[top : top + h, left : left + w]


def img_blur(p: Picture, radius: float, **_: Any) -> Picture:
    return p[0].filter(ImageFilter.GaussianBlur(radius)), p[1]


def img_noise(p: Picture, sigma: float, seed: int, **_: Any) -> Picture:
    pixels = np.asarray(p[0], dtype=np.float32)
    noisy = pixels + np.random.default_rng(seed).normal(0.0, sigma, pixels.shape)
    return Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8)), p[1]


def img_social(p: Picture, long_edge: int, quality: int, **_: Any) -> Picture:
    """A social media upload: cap the long edge, sharpen, recompress."""
    img, mask = p
    scale = min(1.0, long_edge / max(img.width, img.height))
    if scale < 1.0:
        img, mask = img_resize((img, mask), scale)
    img = img.filter(ImageFilter.UnsharpMask(radius=1.0, percent=60, threshold=2))
    return img_jpeg((img, mask), quality)


def img_screenshot(p: Picture, scale: float, bar: int, shade: int, **_: Any) -> Picture:
    """The picture shown in an app and screenshotted: rescaled, framed by UI bars."""
    img, mask = img_resize(p, scale)
    canvas = Image.new("RGB", (img.width, img.height + 2 * bar), (shade, shade, shade))
    draw = ImageDraw.Draw(canvas)
    for i in range(3):  # a few UI glyphs so the bars are not flat colour
        x = 12 + i * max(16, bar)
        draw.rectangle((x, bar // 4, x + bar // 2, bar - bar // 4), fill=(255 - shade,) * 3)
    canvas.paste(img, (0, bar))
    out_mask = None
    if mask is not None:
        out_mask = np.zeros((canvas.height, canvas.width), dtype=bool)
        out_mask[bar : bar + mask.shape[0], : mask.shape[1]] = mask
    return canvas, out_mask


def img_recapture(p: Picture, gamma: float, moire: float, seed: int, **_: Any) -> Picture:
    """A photo of a screen: gamma shift, faint moire, softening, sensor noise."""
    img, mask = p
    pixels = np.asarray(img, dtype=np.float32) / 255.0
    pixels = pixels ** gamma
    h, w = pixels.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    angle = (seed % 90) * math.pi / 180
    pattern = np.sin((xx * math.cos(angle) + yy * math.sin(angle)) * 1.7)
    pixels = pixels + moire * pattern[..., None]
    out = Image.fromarray(np.clip(pixels * 255, 0, 255).astype(np.uint8))
    out = out.filter(ImageFilter.GaussianBlur(0.6))
    return img_noise((out, mask), 3.0, seed)


def img_skew(p: Picture, degrees: float, **_: Any) -> Picture:
    """A page fed through a scanner a little off square. White fill, mask follows."""
    img, mask = p
    rotated = img.rotate(degrees, resample=Image.Resampling.BILINEAR, expand=False,
                         fillcolor=(255, 255, 255))
    out_mask = None
    if mask is not None:
        spun = _mask_image(mask).rotate(degrees, resample=Image.Resampling.NEAREST,
                                        expand=False, fillcolor=0)
        out_mask = _mask_array(spun)
    return rotated, out_mask


def img_photocopy(p: Picture, quality: int, **_: Any) -> Picture:
    """An office copier: contrast pulled toward grey, a little blur, then JPEG."""
    img, mask = p
    pixels = np.asarray(img, dtype=np.float32)
    pixels = pixels * 0.75 + 32.0
    soft = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
    soft = soft.filter(ImageFilter.GaussianBlur(0.7))
    return img_jpeg((soft, mask), quality)


def img_glare(p: Picture, strength: float, cx: float, cy: float, rx: float, ry: float,
              **_: Any) -> Picture:
    """A lamp reflecting off a plastic card or a glossy page. The edit mask stays put."""
    img, mask = p
    pixels = np.asarray(img, dtype=np.float32)
    h, w = pixels.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    nx = (xx - cx * w) / max(1.0, rx * w)
    ny = (yy - cy * h) / max(1.0, ry * h)
    blob = np.clip(1.0 - (nx * nx + ny * ny), 0.0, 1.0) ** 2
    # A second, thin band: a lamp across a plastic sleeve, not one smooth ellipse.
    band = np.exp(-((ny * 6.0) ** 2)) * np.clip(1.0 - np.abs(nx), 0.0, 1.0)
    pixels = pixels + strength * np.maximum(blob, 0.35 * band)[..., None]
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8)), mask


def img_shadow(p: Picture, edge: str, strength: float, **_: Any) -> Picture:
    """A hand or a fold darkening one side of a photographed page."""
    img, mask = p
    pixels = np.asarray(img, dtype=np.float32)
    h, w = pixels.shape[:2]
    if edge == "left":
        ramp = np.linspace(1.0 - strength, 1.0, w, dtype=np.float32)[None, :]
    elif edge == "right":
        ramp = np.linspace(1.0, 1.0 - strength, w, dtype=np.float32)[None, :]
    elif edge == "top":
        ramp = np.linspace(1.0 - strength, 1.0, h, dtype=np.float32)[:, None]
    else:
        ramp = np.linspace(1.0, 1.0 - strength, h, dtype=np.float32)[:, None]
    return Image.fromarray(np.clip(pixels * ramp[..., None], 0, 255).astype(np.uint8)), mask


IMAGE_OPS: Final[dict[str, Callable[..., Picture]]] = {
    "jpeg": img_jpeg, "webp": img_webp, "resize": img_resize, "crop": img_crop,
    "blur": img_blur, "noise": img_noise, "social": img_social,
    "screenshot": img_screenshot, "recapture": img_recapture,
    "skew": img_skew, "photocopy": img_photocopy, "glare": img_glare, "shadow": img_shadow,
}


def _image_params(name: str, rng: random.Random) -> dict[str, Any]:
    if name == "jpeg":
        return {"quality": rng.randint(30, 90)}
    if name == "webp":
        return {"quality": rng.randint(40, 90)}
    if name == "resize":
        return {"scale": round(rng.uniform(0.25, 0.9), 3)}
    if name == "crop":
        return {"keep": round(rng.uniform(0.55, 0.95), 3), "x": round(rng.random(), 3),
                "y": round(rng.random(), 3)}
    if name == "blur":
        return {"radius": round(rng.uniform(0.4, 1.8), 2)}
    if name == "noise":
        return {"sigma": round(rng.uniform(2.0, 9.0), 2), "seed": rng.randrange(2**31)}
    if name == "social":
        return {"long_edge": rng.choice([720, 1080, 1280]), "quality": rng.randint(68, 88)}
    if name == "screenshot":
        return {"scale": round(rng.uniform(0.5, 1.0), 3), "bar": rng.randint(24, 72),
                "shade": rng.choice([18, 32, 240, 250])}
    if name == "skew":
        sign = -1 if rng.random() < 0.5 else 1
        return {"degrees": round(sign * rng.uniform(0.4, 2.5), 2)}
    if name == "photocopy":
        return {"quality": rng.randint(35, 70)}
    if name == "glare":
        return {"strength": round(rng.uniform(40.0, 90.0), 1),
                "cx": round(rng.uniform(0.3, 0.7), 3), "cy": round(rng.uniform(0.15, 0.55), 3),
                "rx": round(rng.uniform(0.12, 0.35), 3), "ry": round(rng.uniform(0.08, 0.22), 3)}
    if name == "shadow":
        return {"edge": rng.choice(["left", "right", "top", "bottom"]),
                "strength": round(rng.uniform(0.25, 0.55), 2)}
    return {"gamma": round(rng.uniform(0.8, 1.25), 3), "moire": round(rng.uniform(0.01, 0.05), 3),
            "seed": rng.randrange(2**31)}


def damage_image(img: Image.Image, mask: np.ndarray | None, chain: Sequence[Op]) -> Picture:
    picture: Picture = (img.convert("RGB"), mask)
    for op in chain:
        picture = IMAGE_OPS[op.name](picture, **op.params)
    return picture



# --------------------------------------------------------------------------- chains
# Weights are how often a real transmission uses that operation.
# Scan: office JPEG, photocopier, a crooked feeder.
# Photo: glare and shadow on a card, screen moire, a tight crop, chat apps.
# Digital: chat recompression and screenshots. The clean slice stays lossless,
# which is the case DCT-only detectors fail (a PNG never had JPEG blocks).

FAMILIES: Final[dict[Lane, dict[str, float]]] = {
    Lane.SCAN: {"jpeg": 4, "resize": 3, "photocopy": 3, "skew": 2, "social": 2,
                "blur": 1, "noise": 1, "screenshot": 1},
    Lane.PHOTO: {"jpeg": 3, "glare": 3, "shadow": 2, "recapture": 2, "crop": 2,
                 "resize": 2, "social": 2, "blur": 2, "noise": 1},
    Lane.DIGITAL: {"jpeg": 4, "screenshot": 3, "resize": 3, "webp": 2, "social": 2, "blur": 1},
}


def sample_chain(lane: Lane, rng: random.Random, *, max_ops: int = 3) -> list[Op]:
    """Draw one damage chain. Never looks at the label: genuine and forged share it."""
    lane = Lane.parse(lane)
    weights = dict(FAMILIES[lane])
    count = min(max_ops, rng.choices([1, 2, 3], weights=[2, 2, 1])[0])
    names: list[str] = []
    for _ in range(count):
        options = [n for n in weights if n not in names]
        if not options:
            break
        names.append(rng.choices(options, weights=[weights[n] for n in options])[0])
    return [Op(name, _image_params(name, rng)) for name in names]


def parse_chain(text: str) -> list[Op]:
    """'jpeg:quality=40;resize:scale=0.5' -> ops, for the CLI."""
    ops = []
    for part in filter(None, (p.strip() for p in text.split(";"))):
        name, _, rest = part.partition(":")
        params: dict[str, Any] = {}
        for pair in filter(None, rest.split(",")):
            key, _, value = pair.partition("=")
            try:
                params[key] = int(value)
            except ValueError:
                try:
                    params[key] = float(value)
                except ValueError:
                    params[key] = value
        ops.append(Op(name.strip(), params))
    return ops


def apply_to_file(lane: Lane, src: Path, dst: Path, chain: Sequence[Op]) -> None:
    """Damage one page (the miner-facing `honmono damage` command)."""
    Lane.parse(lane)
    with Image.open(src) as opened:
        img, _ = damage_image(opened, None, chain)
    img.save(dst)
