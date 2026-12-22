"""Decoding and preprocessing: a document page -> the arrays a model sees.

The validator does all decoding, so every model gets exactly the same input
and model code never parses an untrusted file. Each package's
model_config.yaml carries a ``preprocessing`` block that this module parses
and applies. Miners train with these same functions. Every lane is a page
image plus a 16-number structure vector. PDFs are turned into that pair by
the owner; miner code does not parse them.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from PIL import Image

from honmono.core.hashing import canonical_json, sha256_bytes
from honmono.core.lanes import Lane

FITS: Final[tuple[str, ...]] = ("stretch", "center_crop", "letterbox")
LAYOUTS: Final[tuple[str, ...]] = ("nchw", "nhwc")
# "uint8" (the default) hands the model raw 0..255 pixels and lets it cast and
# normalise on the CPU.
# "unit" (float 0..1) and "byte" (float 0..255) are for models that want the
# validator to normalise.
SCALES: Final[tuple[str, ...]] = ("uint8", "unit", "byte")
INTERPOLATIONS: Final[dict[str, int]] = {
    "nearest": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}
MIN_SIDE: Final[int] = 16
MAX_SIDE: Final[int] = 2048


class PreprocessError(ValueError):
    pass


# --------------------------------------------------------------------------- specs


def _size(value: Any, default: tuple[int, int]) -> tuple[int, int]:
    if value is None:
        return default
    if isinstance(value, int):
        value = [value, value]
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise PreprocessError("size must be [height, width]")
    h, w = (int(v) for v in value)
    if not (MIN_SIDE <= h <= MAX_SIDE and MIN_SIDE <= w <= MAX_SIDE):
        raise PreprocessError(f"size sides must be between {MIN_SIDE} and {MAX_SIDE}")
    return h, w


def _choice(block: dict[str, Any], key: str, options: tuple[str, ...], default: str) -> str:
    value = str(block.get(key, default)).strip().lower()
    if value not in options:
        raise PreprocessError(f"{key} must be one of {', '.join(options)}, got {value!r}")
    return value


def _triple(value: Any, key: str) -> tuple[float, float, float] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise PreprocessError(f"{key} must list three numbers (R, G, B)")
    out = tuple(float(v) for v in value)
    if key == "std" and any(v <= 0 for v in out):
        raise PreprocessError("std values must be positive")
    return out  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class ImagePrep:
    size: tuple[int, int] = (224, 224)
    fit: str = "letterbox"
    interpolation: str = "bilinear"
    layout: str = "nchw"
    scale: str = "uint8"
    mean: tuple[float, float, float] | None = None
    std: tuple[float, float, float] | None = None

    @classmethod
    def parse(cls, block: dict[str, Any]) -> ImagePrep:
        block = alias_keys(block)
        prep = cls(
            size=_size(block.get("size"), (224, 224)),
            fit=_choice(block, "fit", FITS, "letterbox"),
            interpolation=_choice(block, "interpolation", tuple(INTERPOLATIONS), "bilinear"),
            layout=_choice(block, "layout", LAYOUTS, "nchw"),
            scale=_choice(block, "scale", SCALES, "uint8"),
            mean=_triple(block.get("mean"), "mean"),
            std=_triple(block.get("std"), "std"),
        )
        if prep.scale == "uint8" and (prep.mean is not None or prep.std is not None):
            raise PreprocessError("mean and std need scale 'unit' or 'byte', not 'uint8'")
        # Float tensors of large pages blow the 32 MiB protocol frame (L).
        if prep.scale in ("unit", "byte"):
            h, w = prep.size
            nbytes = h * w * 3 * 4  # float32
            if nbytes > 32 * 1024 * 1024:
                raise PreprocessError(
                    f"float scale at size {list(prep.size)} is {nbytes} bytes per page; "
                    "use a smaller size or scale 'uint8'"
                )
        return prep


def alias_keys(block: dict[str, Any]) -> dict[str, Any]:
    """Accept ``resize`` from a plain classifier package as a centre crop.

    Honmono's own keys win when both are present.
    """
    out = dict(block)
    if "resize" in out and "size" not in out:
        out["size"] = out["resize"]
        out.setdefault("fit", "center_crop")
    normalize = out.get("normalize")
    if isinstance(normalize, dict) and "mean" not in out:
        out.pop("normalize", None)
    return out


Prep = ImagePrep


def parse_preprocessing(lane: Lane | str, block: dict[str, Any] | None) -> Prep:
    """Every lane is a document page. The validator decodes it as an image."""
    Lane.parse(lane)
    return ImagePrep.parse(dict(block or {}))


def prep_key(prep: Prep) -> str:
    """Cache key: two models with the same preprocessing share decoded inputs."""
    body = {"kind": type(prep).__name__, **asdict(prep)}
    return sha256_bytes(canonical_json(body))[:16]


# --------------------------------------------------------------------------- geometry


@dataclass(frozen=True, slots=True)
class Geometry:
    """How a (src_w, src_h) picture maps onto the model's (w, h) input."""

    resize: tuple[int, int]  # (w, h) after scaling
    crop: tuple[int, int, int, int] | None  # box inside the resized picture
    paste: tuple[int, int] | None  # offset on the output canvas (letterbox)
    out: tuple[int, int]  # (w, h)


def geometry(src_w: int, src_h: int, size: tuple[int, int], fit: str) -> Geometry:
    out_h, out_w = size
    if fit == "stretch":
        return Geometry((out_w, out_h), None, None, (out_w, out_h))
    if fit == "center_crop":
        scale = max(out_w / src_w, out_h / src_h)
        rw, rh = max(out_w, round(src_w * scale)), max(out_h, round(src_h * scale))
        left, top = (rw - out_w) // 2, (rh - out_h) // 2
        return Geometry((rw, rh), (left, top, left + out_w, top + out_h), None, (out_w, out_h))
    scale = min(out_w / src_w, out_h / src_h)
    rw, rh = max(1, min(out_w, round(src_w * scale))), max(1, min(out_h, round(src_h * scale)))
    return Geometry((rw, rh), None, ((out_w - rw) // 2, (out_h - rh) // 2), (out_w, out_h))


def _apply(picture: Image.Image, geo: Geometry, resample: int, fill: int | tuple) -> Image.Image:
    resized = picture.resize(geo.resize, resample=resample)
    if geo.crop is not None:
        return resized.crop(geo.crop)
    if geo.paste is not None:
        canvas = Image.new(picture.mode, geo.out, fill)
        canvas.paste(resized, geo.paste)
        return canvas
    return resized


def _finish(pixels: np.ndarray, scale: str, mean, std, layout: str) -> np.ndarray:
    """uint8 HWC (or FHWC) -> the model's dtype and layout."""
    if scale == "uint8":
        out_u8 = np.moveaxis(pixels, -1, -3) if layout == "nchw" else pixels
        return np.ascontiguousarray(out_u8, dtype=np.uint8)
    out = pixels.astype(np.float32)
    if scale == "unit":
        out /= 255.0
    if mean is not None:
        out -= np.asarray(mean, dtype=np.float32)
    if std is not None:
        out /= np.asarray(std, dtype=np.float32)
    if layout == "nchw":
        out = np.moveaxis(out, -1, -3)
    return np.ascontiguousarray(out, dtype=np.float32)


# --------------------------------------------------------------------------- image


def shape_picture(picture: Image.Image, prep: ImagePrep) -> np.ndarray:
    """An RGB picture -> the model's input array (resize, crop, scale, layout)."""
    geo = geometry(picture.width, picture.height, prep.size, prep.fit)
    shaped = _apply(picture.convert("RGB"), geo, INTERPOLATIONS[prep.interpolation], (0, 0, 0))
    return _finish(np.asarray(shaped, dtype=np.uint8), prep.scale, prep.mean, prep.std, prep.layout)


def load_image(path: str | Path, prep: ImagePrep) -> tuple[np.ndarray, dict[str, Any]]:
    with Image.open(path) as opened:
        picture = opened.convert("RGB")
    return shape_picture(picture, prep), {"width": picture.width, "height": picture.height}


def load_mask(path: str | Path) -> np.ndarray:
    """A stored answer mask: white (>127) marks the fake region."""
    with Image.open(path) as opened:
        return np.asarray(opened.convert("L"), dtype=np.uint8) > 127


def transform_mask(mask: np.ndarray, size: tuple[int, int], fit: str) -> np.ndarray:
    """Map a full resolution answer mask onto a model's input grid."""
    src_h, src_w = mask.shape
    geo = geometry(src_w, src_h, size, fit)
    picture = Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
    shaped = _apply(picture, geo, Image.Resampling.NEAREST, 0)
    return np.asarray(shaped, dtype=np.uint8) > 127


def untransform_mask(
    pred: np.ndarray, src_w: int, src_h: int, size: tuple[int, int], fit: str
) -> np.ndarray:
    """Map a model-grid prediction back onto the stored mask resolution (M1)."""
    geo = geometry(src_w, src_h, size, fit)
    pred_img = Image.fromarray(pred.astype(np.uint8) * 255, mode="L")
    if geo.paste is not None:
        px, py = geo.paste
        rw, rh = geo.resize
        content = pred_img.crop((px, py, px + rw, py + rh))
        return np.asarray(content.resize((src_w, src_h), Image.Resampling.NEAREST)) > 127
    if geo.crop is not None:
        canvas = Image.new("L", geo.resize, 0)
        left, top, _, _ = geo.crop
        canvas.paste(pred_img, (left, top))
        return np.asarray(canvas.resize((src_w, src_h), Image.Resampling.NEAREST)) > 127
    return np.asarray(pred_img.resize((src_w, src_h), Image.Resampling.NEAREST)) > 127


def _structure(path: Path) -> np.ndarray:
    """The locked 16-vector beside a page, or image stats when a miner scores a loose file."""
    from honmono.media.pdfdoc import STRUCTURE_DIM, document_vector

    side = path.with_name(path.stem + ".struct.json")
    if side.is_file():
        try:
            raw = json.loads(side.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise PreprocessError(f"{side.name} is not valid JSON") from exc
        vector = np.asarray(raw, dtype=np.float32).reshape(-1)
        if vector.shape != (STRUCTURE_DIM,):
            raise PreprocessError(f"{side.name} must hold {STRUCTURE_DIM} numbers")
        return vector
    with Image.open(path) as opened:
        return document_vector(opened.convert("RGB"))


def load_item(path: str | Path, lane: Lane | str, prep: Prep) -> tuple[dict[str, np.ndarray], dict]:
    """Decode one document page into the image and the structure vector."""
    Lane.parse(lane)
    if not isinstance(prep, ImagePrep):
        raise PreprocessError("document lanes take an image preprocessing block")
    path = Path(path)
    array, meta = load_image(path, prep)
    return {"inputs": array, "structure": _structure(path)}, meta
