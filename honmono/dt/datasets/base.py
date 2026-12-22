"""Shared helpers for filesystem forgery corpora."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from pathlib import Path

from honmono.core.lanes import Lane
from honmono.dt.datasets.types import Domain, ForgerySample, Split

IMAGE_EXTS: frozenset[str] = frozenset({
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp",
})


def env_root(name: str, default: str = "") -> Path | None:
    raw = (os.environ.get(name) or default).strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    return path if path.is_dir() else None


def is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTS


def list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.rglob("*") if is_image(p))


def sibling_mask(image: Path, mask_dirs: Sequence[Path] | None = None) -> Path | None:
    """Find ``name.png`` / ``name_mask.png`` next to the image or under mask dirs."""
    stems = [
        image.with_name(image.stem + "_mask.png"),
        image.with_name(image.stem + ".mask.png"),
        image.with_suffix(".png").with_name(image.stem + "_gt.png"),
        image.with_suffix(".png"),
    ]
    # Prefer explicit mask filenames in same dir.
    for candidate in (
        image.parent / f"{image.stem}_mask.png",
        image.parent / f"{image.stem}.mask.png",
        image.parent / "masks" / f"{image.stem}.png",
        image.parent / "SegmentationClass" / f"{image.stem}.png",
    ):
        if candidate.is_file() and candidate != image:
            return candidate
    if mask_dirs:
        for root in mask_dirs:
            for name in (f"{image.stem}.png", f"{image.stem}_mask.png", f"{image.stem}.jpg"):
                candidate = root / name
                if candidate.is_file():
                    return candidate
    del stems
    return None


def parse_split_file(path: Path) -> list[str]:
    if not path.is_file():
        return []
    lines = []
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        # RTM / VOC style: id or relative path
        lines.append(Path(line).stem if "/" not in line and "\\" not in line else line)
    return lines


class DatasetLoader(ABC):
    """One corpus → list of ``ForgerySample``."""

    name: str = ""
    domain: Domain = Domain.UNKNOWN
    default_lane: Lane | None = None

    def __init__(self, root: Path | None) -> None:
        self.root = Path(root) if root is not None else None

    @property
    def available(self) -> bool:
        return self.root is not None and self.root.is_dir()

    @abstractmethod
    def iter_samples(self, split: Split = Split.TRAIN) -> Iterable[ForgerySample]:
        ...

    def load(self, split: Split = Split.TRAIN) -> list[ForgerySample]:
        if not self.available:
            return []
        return list(self.iter_samples(split))
