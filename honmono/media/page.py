"""One page decode path shared by the exam factory and the serving API (M4)."""

from __future__ import annotations

import io
from typing import Final

import numpy as np
from PIL import Image

from honmono.media.pdfdoc import _MAX_SIDE, document_vector, page_from_pdf

# Refuse pages whose geometry is absurd before any rasterisation (N5). 14400 pt
# is 200 inches; a real page never comes close.
_MAX_PAGE_POINTS: Final[float] = 14400.0
_PDF_DPI: Final[float] = 150.0


class PdfTooLarge(ValueError):
    """The PDF page geometry is too large to rasterise safely."""


def cap_long_edge(image: Image.Image, max_side: int = _MAX_SIDE) -> Image.Image:
    if max(image.size) <= max_side:
        return image
    out = image.copy()
    out.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return out


def _pdfium_page(data: bytes, max_side: int) -> Image.Image | None:
    """Prefer pdfium when installed (M4); else None. Scales before rendering (N5)."""
    try:
        import pypdfium2 as pdfium
    except ImportError:
        return None
    try:
        doc = pdfium.PdfDocument(data)
        if len(doc) < 1:
            return None
        page = doc[0]
        width_pt, height_pt = (float(v) for v in page.get_size())
    except Exception:  # noqa: BLE001 - fall back to the built-in rasteriser
        return None
    long_pt = max(width_pt, height_pt)
    if long_pt > _MAX_PAGE_POINTS:
        raise PdfTooLarge(f"PDF page long edge {long_pt:.0f} pt exceeds {_MAX_PAGE_POINTS:.0f} pt")
    # Pick the scale so the rendered long edge never passes max_side: never
    # render at 150 DPI then cap, which would build a huge bitmap first (N5).
    scale = _PDF_DPI / 72.0
    if long_pt > 0 and long_pt * scale > max_side:
        scale = max_side / long_pt
    try:
        bitmap = page.render(scale=scale).to_pil()
    except Exception:  # noqa: BLE001 - fall back to the built-in rasteriser
        return None
    return bitmap.convert("RGB")


def rasterize_pdf(data: bytes, *, max_side: int = _MAX_SIDE) -> Image.Image:
    """Deterministic PDF → RGB page. Same function for exams and customer uploads.

    Uses pypdfium2 when available (scale chosen up front from the page size so
    the rendered long edge stays within ``max_side``); otherwise the built-in
    JPEG/text rasteriser. Both paths then share ``cap_long_edge``.
    """
    image = _pdfium_page(data, max_side)
    if image is None:
        image = page_from_pdf(data)
    return cap_long_edge(image, max_side)


def decode_digital(data: bytes, *, max_side: int = _MAX_SIDE) -> tuple[Image.Image, np.ndarray]:
    """RGB page plus structure vector for a digital-lane PDF."""
    image = rasterize_pdf(data, max_side=max_side)
    return image, document_vector(image, data)


def decode_image(data: bytes, *, max_side: int = _MAX_SIDE) -> tuple[Image.Image, np.ndarray]:
    with Image.open(io.BytesIO(data)) as opened:
        opened.load()
        image = opened.convert("RGB")
    image = cap_long_edge(image, max_side)
    return image, document_vector(image)
