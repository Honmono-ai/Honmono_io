"""Real Text Manipulation (RTM) — manually edited text/doc images."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from honmono.core.lanes import Lane
from honmono.dt.datasets.base import (
    DatasetLoader,
    is_mask_path,
    list_images,
    mask_is_all_zero,
    parse_split_file,
)
from honmono.dt.datasets.types import Domain, ForgerySample, Split


class RtmLoader(DatasetLoader):
    """Supports both ASC-Former / VOC layout and Doc-Protocol ``images/ + masks/`` layout::

        root/
          train/|test/              (optional split dir)
            images/ | JPEGImages/
            masks/  | SegmentationClass/
          train.txt | val.txt | test.txt  (optional VOC split list)
    """

    name = "rtm"
    domain = Domain.GENERAL_DOC
    default_lane = Lane.DIGITAL

    def iter_samples(self, split: Split = Split.TRAIN) -> Iterable[ForgerySample]:
        assert self.root is not None
        base = self._split_root(split)

        images = next(
            (base / d for d in ("JPEGImages", "images", "img") if (base / d).is_dir()),
            base,
        )
        masks = next(
            (base / d for d in ("SegmentationClass", "masks", "mask", "gt") if (base / d).is_dir()),
            base / "masks",
        )
        split_name = {
            Split.TRAIN: "train.txt",
            Split.VAL: "val.txt",
            Split.TEST: "test.txt",
            Split.HOLDOUT: "holdout.txt",
        }[split]
        ids = parse_split_file(base / split_name) or parse_split_file(self.root / split_name)
        if ids:
            for entry in ids:
                stem = Path(entry).stem
                img = _find_image(images, stem)
                if img is None:
                    continue
                mask = _find_mask(masks, stem)
                if mask is not None and mask_is_all_zero(mask):
                    label = 0
                    mask = None
                else:
                    label = 1 if mask is not None else _infer_label(img)
                yield ForgerySample(
                    image=img,
                    label=label,
                    mask=mask if label == 1 else None,
                    dataset=self.name,
                    domain=self.domain,
                    lane=self.default_lane,
                    family="text_edit" if label else "authentic",
                    split=split,
                    sample_id=stem,
                )
            return

        # No split file: walk images dir ONLY (never treat masks/ files as document images).
        for img in list_images(images):
            if is_mask_path(img, root=base):
                continue
            if masks.is_dir() and (masks == img.parent or masks in img.parents):
                continue
            mask = _find_mask(masks, img.stem)
            if mask is not None and mask_is_all_zero(mask):
                label = 0
                mask = None
            else:
                label = 1 if mask is not None else _infer_label(img)
            yield ForgerySample(
                image=img,
                label=label,
                mask=mask if label == 1 else None,
                dataset=self.name,
                domain=self.domain,
                lane=self.default_lane,
                family="text_edit" if label else "authentic",
                split=split,
                sample_id=img.stem,
            )

    def _split_root(self, split: Split) -> Path:
        assert self.root is not None
        for name in (split.value, split.value.capitalize()):
            cand = self.root / name
            if cand.is_dir():
                return cand
        # If only test/ exists (legacy promotion), fall back cleanly rather than returning 0.
        if split == Split.TRAIN and (self.root / "test").is_dir():
            return self.root / "test"
        return self.root


def _find_image(folder: Path, stem: str) -> Path | None:
    for ext in (".jpg", ".jpeg", ".png", ".bmp"):
        path = folder / f"{stem}{ext}"
        if path.is_file():
            return path
    matches = list(folder.glob(f"{stem}.*"))
    return matches[0] if matches else None


def _find_mask(folder: Path, stem: str) -> Path | None:
    if not folder.is_dir():
        return None
    for name in (
        f"{stem}.png",
        f"{stem}_mask.png",
        f"{stem}.jpg",
        f"{stem}.bmp",
    ):
        path = folder / name
        if path.is_file():
            return path
    return None


def _infer_label(img: Path) -> int:
    name = img.name.lower()
    if any(tag in name for tag in ("fake", "tamp", "forge", "attack")):
        return 1
    return 0
