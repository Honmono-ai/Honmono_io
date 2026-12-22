"""The three document lanes and their limits.

Every lane is one page image. The lanes differ by how the document was
captured, because that is how fraud arrives and because a detector that
wins on clean office scans often fails on a phone photo or a PNG that
never went through JPEG.

  scan     a flat page: scanner, photocopy, or a phone held square-on
  photo    a handheld photo of a physical document or identity card
  digital  a born-digital page (a PDF or screenshot rasterised to an image)
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Final


class Lane(str, Enum):
    SCAN = "scan"
    PHOTO = "photo"
    DIGITAL = "digital"

    @classmethod
    def parse(cls, value: str | Lane) -> Lane:
        try:
            return cls(str(value.value if isinstance(value, Lane) else value).strip().lower())
        except ValueError as exc:
            known = ", ".join(lane.value for lane in cls)
            raise ValueError(f"unknown lane {value!r}; known: {known}") from exc


@dataclass(frozen=True, slots=True)
class LaneSpec:
    lane: Lane
    # p95 time per page, measured outside the sandbox on one CPU thread.
    speed_limit_ms: float
    # Total bytes of the lane folder (weights, code and config).
    max_package_bytes: int
    # Every lane localises with a pixel mask of the edited region.
    location: str
    media_suffixes: tuple[str, ...]


_IMAGES: Final[tuple[str, ...]] = (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff")
_MIB: Final[int] = 1024**2

LANE_SPECS: Final[dict[Lane, LaneSpec]] = {
    Lane.SCAN: LaneSpec(
        lane=Lane.SCAN,
        speed_limit_ms=1500.0,
        max_package_bytes=512 * _MIB,
        location="mask",
        media_suffixes=_IMAGES,
    ),
    Lane.PHOTO: LaneSpec(
        lane=Lane.PHOTO,
        speed_limit_ms=1500.0,
        max_package_bytes=512 * _MIB,
        location="mask",
        media_suffixes=_IMAGES,
    ),
    Lane.DIGITAL: LaneSpec(
        lane=Lane.DIGITAL,
        speed_limit_ms=2000.0,
        max_package_bytes=512 * _MIB,
        location="mask",
        media_suffixes=_IMAGES + (".pdf",),
    ),
}

LANES: Final[tuple[Lane, ...]] = (Lane.SCAN, Lane.PHOTO, Lane.DIGITAL)


def spec_for(lane: str | Lane) -> LaneSpec:
    return LANE_SPECS[Lane.parse(lane)]
