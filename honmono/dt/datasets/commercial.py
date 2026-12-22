"""Commercially cleared / proprietary corpus loader (D13).

Expected layout under ``HONMONO_DS_COMMERCIAL`` or ``HONMONO_DATA_ROOT/commercial``::

    commercial/{lane}/authentic/*.{png,jpg}
    commercial/{lane}/forged/*.{png,jpg}
    commercial/{lane}/masks/<stem>.png   (or <stem>_mask.png next to forged image)
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from honmono.core.lanes import Lane
from honmono.dt.datasets.base import DatasetLoader, list_images
from honmono.dt.datasets.types import Domain, ForgerySample, Split

_AUTH_DIRS = ("authentic", "bonafide", "genuine", "real", "pristine")
_FAKE_DIRS = ("forged", "tampered", "fake", "attack")


def _find_mask(img: Path, lane_root: Path) -> Path | None:
    stem = img.stem
    candidates = [
        img.with_name(f"{stem}_mask.png"),
        img.with_name(f"{stem}.mask.png"),
        lane_root / "masks" / f"{stem}.png",
        lane_root / "masks" / f"{stem}_mask.png",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


class CommercialCorpusLoader(DatasetLoader):
    """Loader for a lane-specific commercially licensed / owned dataset folder."""

    name = "commercial"
    domain = Domain.GENERAL_DOC
    default_lane = Lane.DIGITAL

    def __init__(self, root: Path | None, *, lane: Lane) -> None:
        self._lane = Lane.parse(lane)
        self.name = f"commercial_{self._lane.value}"
        self.default_lane = self._lane
        self.domain = (
            Domain.BANKING
            if self._lane == Lane.SCAN
            else (Domain.IDENTITY if self._lane == Lane.PHOTO else Domain.GENERAL_DOC)
        )
        super().__init__(root)

    def iter_samples(self, split: Split = Split.TRAIN) -> Iterator[ForgerySample]:
        if not self.available or self.root is None:
            return
        lane_dir = self.root / self._lane.value
        base = lane_dir if lane_dir.is_dir() else self.root
        split_dir = base / split.value
        search = split_dir if split_dir.is_dir() else base

        for folder_name in _AUTH_DIRS:
            folder = search / folder_name
            if not folder.is_dir():
                continue
            for img in list_images(folder):
                if img.stem.endswith("_mask") or img.name.endswith(".mask.png"):
                    continue
                yield ForgerySample(
                    dataset=self.name,
                    sample_id=f"auth:{img.relative_to(search)}",
                    image=img,
                    label=0,
                    mask=None,
                    domain=self.domain,
                    split=split,
                    lane=self._lane,
                    family="authentic",
                )
        for folder_name in _FAKE_DIRS:
            folder = search / folder_name
            if not folder.is_dir():
                continue
            for img in list_images(folder):
                if img.stem.endswith("_mask") or img.name.endswith(".mask.png"):
                    continue
                yield ForgerySample(
                    dataset=self.name,
                    sample_id=f"forged:{img.relative_to(search)}",
                    image=img,
                    label=1,
                    mask=_find_mask(img, search),
                    domain=self.domain,
                    split=split,
                    lane=self._lane,
                    family="forged",
                )
