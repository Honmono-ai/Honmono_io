"""Turn an upload into the page image and the 16-number structure vector.

The same caps as the exam apply here: 32 MiB, a long side of 2048, and a
PDF stream that inflates without a bound is dropped. Miner code never sees
these bytes. Digital PDFs use the same raster path as the exam factory (M4).
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from honmono.core.lanes import Lane
from honmono.media.page import decode_digital, decode_image
from honmono.media.pdfdoc import _MAX_PDF

MAX_UPLOAD_BYTES = _MAX_PDF


class Reject(ValueError):
    """The upload is not a page this service will score."""


def read_page(data: bytes, lane: Lane) -> tuple[Image.Image, np.ndarray]:
    """One RGB page and its structure vector. A PDF is only valid on digital."""
    if not data:
        raise Reject("the file is empty")
    if len(data) > MAX_UPLOAD_BYTES:
        raise Reject("the file is larger than 32 MiB")
    if data.startswith(b"%PDF-"):
        if lane is not Lane.DIGITAL:
            raise Reject("a PDF belongs on the digital lane")
        try:
            return decode_digital(data)
        except ValueError as exc:
            raise Reject("the PDF is not a page this service will score") from exc
    try:
        image, vector = decode_image(data)
    except Image.DecompressionBombError as exc:
        raise Reject("the image is larger than a page") from exc
    except (OSError, ValueError) as exc:
        raise Reject("the file is not a page image or a PDF") from exc
    if image.width < 1 or image.height < 1:
        raise Reject("the image is empty")
    return image, vector
