"""PDF and scan features the validator computes before a model runs.

Miner code never parses a PDF. The owner stores the original PDF in the
exam, this module turns it into a fixed 16-number vector plus a page
image, and every validator recomputes nothing: the vector is locked in
the exam next to the image. Counts (extra %%EOF, fonts, JavaScript) are
the signals a pixel raster throws away.

A scanned PDF is one with an embedded JPEG. A born-digital PDF is text.
Both become one RGB page plus the same vector, so a CPU model can use
either clue. The raster is deterministic: the largest embedded JPEG, or
the extracted text drawn on a white A4 page.
"""

from __future__ import annotations

import io
import re
import zlib
from typing import Final

import numpy as np
from PIL import Image, ImageDraw

STRUCTURE_DIM: Final[int] = 16
_MAX_PDF: Final[int] = 32 * 1024 * 1024
_MAX_STREAMS: Final[int] = 32
_MAX_COMPRESSED: Final[int] = 2 * 1024 * 1024
_MAX_INFLATED: Final[int] = 8 * 1024 * 1024
_MAX_SIDE: Final[int] = 2048
_A4: Final[tuple[int, int]] = (1240, 1754)  # 150 dpi, so a stamp still has pixels
_LITERAL = re.compile(rb"\((?:\\.|[^\\)])*\)")
_PAGE = re.compile(rb"/Type\s*/Page(?!s)")
_FONT = re.compile(rb"/BaseFont\s*/[^\s/<>\[\]()]+")


def _inflate_one(raw: bytes) -> bytes:
    """Inflate one stream, or return nothing if it would grow past the cap."""
    if len(raw) > _MAX_COMPRESSED:
        return b""
    decomp = zlib.decompressobj()
    try:
        out = decomp.decompress(raw, _MAX_INFLATED)
    except zlib.error:
        return b""
    if decomp.unconsumed_tail or not decomp.eof:
        return b""
    return out


def _inflate(data: bytes) -> list[bytes]:
    """Raw PDF bytes plus every FlateDecode stream that inflates."""
    if len(data) > _MAX_PDF:
        data = data[:_MAX_PDF]
    parts = [data]
    start = 0
    while len(parts) <= _MAX_STREAMS:
        mark = data.find(b"stream", start)
        if mark < 0:
            break
        begin = mark + len(b"stream")
        if begin < len(data) and data[begin:begin + 1] == b"\r":
            begin += 1
        if begin < len(data) and data[begin:begin + 1] == b"\n":
            begin += 1
        end = data.find(b"endstream", begin)
        if end < 0:
            break
        raw = data[begin:end].rstrip(b"\r\n")
        header = data[max(0, mark - 300):mark]
        if b"FlateDecode" in header:
            raw = _inflate_one(raw)
        elif len(raw) > _MAX_INFLATED:
            raw = b""
        if raw:
            parts.append(raw)
        start = end + len(b"endstream")
    return parts


def _largest_jpeg(chunks: list[bytes]) -> bytes | None:
    best: bytes | None = None
    for chunk in chunks:
        start = 0
        while True:
            begin = chunk.find(b"\xff\xd8\xff", start)
            if begin < 0:
                break
            end = chunk.find(b"\xff\xd9", begin + 3)
            if end < 0:
                break
            blob = chunk[begin:end + 2]
            if best is None or len(blob) > len(best):
                best = blob
            start = end + 2
    return best


def _literals(chunks: list[bytes]) -> list[str]:
    found: list[str] = []
    for chunk in chunks:
        for match in _LITERAL.finditer(chunk):
            raw = match.group()[1:-1]
            text = raw.replace(b"\\n", b" ").replace(b"\\r", b" ").replace(b"\\(", b"(").replace(b"\\)", b")")
            try:
                line = text.decode("latin-1")
            except UnicodeError:
                continue
            line = " ".join(line.split())
            if line:
                found.append(line[:120])
    return found


def _fit(image: Image.Image) -> Image.Image:
    """Keep a raster inside the page cap. A huge embedded scan must not land in RAM."""
    if max(image.size) <= _MAX_SIDE:
        return image
    image = image.copy()
    image.thumbnail((_MAX_SIDE, _MAX_SIDE), Image.Resampling.LANCZOS)
    return image


def page_from_pdf(data: bytes) -> Image.Image:
    """One RGB page. Embedded JPEG wins; otherwise the text is drawn on white."""
    chunks = _inflate(data)
    jpeg = _largest_jpeg(chunks)
    if jpeg is not None:
        try:
            with Image.open(io.BytesIO(jpeg)) as opened:
                opened.load()
                return _fit(opened.convert("RGB"))
        except (OSError, ValueError, Image.DecompressionBombError):
            pass
    image = Image.new("RGB", _A4, (255, 255, 255))
    draw = ImageDraw.Draw(image)
    y = 48
    for line in _literals(chunks)[:60]:
        draw.text((48, y), line[:90], fill=(0, 0, 0))
        y += 28
        if y > _A4[1] - 48:
            break
    return image


def _blockiness(pixels: np.ndarray) -> float:
    """How much stronger 8-pixel boundaries are than the pixels inside a block."""
    if pixels.shape[0] < 16 or pixels.shape[1] < 16:
        return 0.0
    grey = pixels.astype(np.float32).mean(axis=2)
    vertical = np.abs(np.diff(grey, axis=1))
    horizontal = np.abs(np.diff(grey, axis=0))
    boundary = np.concatenate([
        vertical[:, 7::8].ravel(), horizontal[7::8, :].ravel(),
    ])
    inside = np.concatenate([
        vertical[:, 1::8].ravel(), horizontal[1::8, :].ravel(),
    ])
    if boundary.size == 0 or inside.size == 0:
        return 0.0
    return float(np.clip((boundary.mean() - inside.mean()) / 32.0, 0.0, 1.0))


def _highpass(pixels: np.ndarray) -> float:
    grey = pixels.astype(np.float32).mean(axis=2)
    residual = np.abs(grey[1:-1, 1:-1] * 4 - grey[:-2, 1:-1] - grey[2:, 1:-1]
                      - grey[1:-1, :-2] - grey[1:-1, 2:])
    if residual.size == 0:
        return 0.0
    return float(np.clip(residual.mean() / 80.0, 0.0, 1.0))


def _image_stats(image: Image.Image) -> tuple[float, float, float, float]:
    """Image stats without absolute width/height (those leaked the label — C3)."""
    rgb = image.convert("RGB")
    pixels = np.asarray(rgb, dtype=np.uint8)
    return (
        float(pixels.mean()) / 255.0,
        float(min(pixels.std(), 128.0) / 128.0),
        _blockiness(pixels),
        _highpass(pixels),
    )


def document_vector(image: Image.Image, pdf: bytes | None = None) -> np.ndarray:
    """16 floats in about 0..1. The same function on the same bytes gives the same vector.

    Slots 10-11 are reserved (always 0): absolute page size used to leak
    genuine vs forged. Callers must compute this on the capped/damaged page.
    """
    mean, std, blocks, residual = _image_stats(image)
    if pdf is None:
        values = [0.0, 1.0 / 20.0, 0.0, 0.0, 0.0, 1.0 / 6.0, 0.0, 0.0, 0.0, 0.0,
                  0.0, 0.0, mean, std, blocks, residual]
        return np.asarray(values, dtype=np.float32)

    chunks = _inflate(pdf)
    corpus = b"\n".join(chunks)
    text = sum(len(line) for line in _literals(chunks))
    values = [
        1.0,
        min(len(_PAGE.findall(corpus)), 20) / 20.0,
        min(text, 8000) / 8000.0,
        min(len(_FONT.findall(corpus)), 30) / 30.0,
        min(corpus.count(b"/Subtype /Image") + corpus.count(b"/Subtype/Image"), 20) / 20.0,
        min(pdf.count(b"%%EOF"), 6) / 6.0,
        1.0 if b"/JavaScript" in corpus or b"/JS " in corpus else 0.0,
        1.0 if b"/AcroForm" in corpus else 0.0,
        1.0 if b"/Producer" in corpus else 0.0,
        1.0 if b"/Creator" in corpus else 0.0,
        0.0, 0.0, mean, std, blocks, residual,
    ]
    return np.asarray(values, dtype=np.float32)
