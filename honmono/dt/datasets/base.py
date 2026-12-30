"""Shared helpers for filesystem forgery corpora."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from functools import lru_cache
from pathlib import Path

from honmono.core.lanes import Lane
from honmono.dt.datasets.types import Domain, ForgerySample, Split

IMAGE_EXTS: frozenset[str] = frozenset({
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp",
})

_SPLIT_DIR_NAMES: frozenset[str] = frozenset({
    "train", "val", "test", "holdout", "trainingset", "testingset",
})


def resolve_split_dir(root: Path, split: Split) -> Path | None:
    """Return the folder for ``split``, or ``None`` if split dirs exist without it.

    Prevents falling back to ``root`` (and mislabeling another split's pages)
    when a corpus is split into ``train/`` / ``test/`` subdirectories and a
    missing split such as ``val`` or ``holdout`` is requested. Flat single-split
    roots (no split subdirectories) still fall back to ``root``.
    """
    for name in (split.value, split.value.capitalize()):
        cand = root / name
        if cand.is_dir():
            return cand
    try:
        has_split_dirs = any(
            child.is_dir() and child.name.lower() in _SPLIT_DIR_NAMES
            for child in root.iterdir()
        )
    except OSError:
        has_split_dirs = False
    if has_split_dirs:
        return None
    return root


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


@lru_cache(maxsize=None)
def _mask_is_all_zero_cached(path_str: str, mtime_ns: int, size: int) -> bool:
    del mtime_ns, size
    try:
        import numpy as np
        from PIL import Image

        with Image.open(path_str) as im:
            arr = np.asarray(im.convert("L"))
        return bool(arr.size == 0 or arr.max() == 0)
    except Exception:  # noqa: BLE001
        return False


def mask_is_all_zero(path: Path) -> bool:
    """Return True if mask image is unreadable-empty or has all zero pixels (authentic crop).

    Results are memoized by ``(resolved_path, mtime_ns, size)`` so each mask file is
    decoded at most once across miners and ticks while staying fresh if modified.
    """
    try:
        st = path.stat()
        resolved = str(path.resolve())
    except OSError:
        return False
    return _mask_is_all_zero_cached(resolved, int(st.st_mtime_ns), int(st.st_size))


def is_mask_path(path: Path, *, root: Path | None = None) -> bool:
    """True when ``path`` sits inside a mask directory or carries a mask filename suffix."""
    stem_low = path.stem.lower()
    name_low = path.name.lower()
    if stem_low.endswith(("_mask", "_gt")) or name_low.endswith(".mask.png"):
        return True
    mask_folder_names = {"masks", "mask", "segmentationclass", "gt"}
    rel_parts = (
        path.relative_to(root).parts[:-1]
        if (root is not None and root in path.parents)
        else path.parts[:-1]
    )
    return any(part.lower() in mask_folder_names for part in rel_parts)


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
