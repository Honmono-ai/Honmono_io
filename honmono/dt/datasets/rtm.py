"""Real Text Manipulation (RTM) — manually edited text/doc images."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from honmono.core.lanes import Lane
from honmono.dt.datasets.base import DatasetLoader, list_images, parse_split_file
from honmono.dt.datasets.types import Domain, ForgerySample, Split


class RtmLoader(DatasetLoader):
    """Expects ASC-Former / RTM layout::

        root/
          JPEGImages/
          SegmentationClass/
          train.txt | val.txt | test.txt
    """

    name = "rtm"
    domain = Domain.GENERAL_DOC
    default_lane = Lane.DIGITAL

    def iter_samples(self, split: Split = Split.TRAIN) -> Iterable[ForgerySample]:
        assert self.root is not None
        images = self.root / "JPEGImages"
        masks = self.root / "SegmentationClass"
        if not images.is_dir():
            # Flat fallback: root contains images
            images = self.root
            masks = self.root / "masks"
        split_name = {
            Split.TRAIN: "train.txt",
            Split.VAL: "val.txt",
            Split.TEST: "test.txt",
            Split.HOLDOUT: "holdout.txt",
        }[split]
        ids = parse_split_file(self.root / split_name)
        if ids:
            for entry in ids:
                stem = Path(entry).stem
                img = _find_image(images, stem)
                if img is None:
                    continue
                mask = _find_mask(masks, stem)
                label = 1 if mask is not None else _infer_label(img)
                yield ForgerySample(
                    image=img,
                    label=label,
                    mask=mask if label == 1 else None,
                    dataset=self.name,
                    domain=self.domain,
                    lane=self.default_lane,
                    family="text_edit",
                    split=split,
                    sample_id=stem,
                )
            return
        # No split file: every image under JPEGImages
        for img in list_images(images):
            mask = _find_mask(masks, img.stem)
            label = 1 if mask is not None else 0
            # Authentic often have empty/absent mask; forged have non-empty mask files.
            if mask is not None and _mask_all_zero(mask):
                label = 0
                mask = None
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
    for ext in (".png", ".jpg", ".bmp"):
        path = folder / f"{stem}{ext}"
        if path.is_file():
            return path
    return None


def _infer_label(img: Path) -> int:
    name = img.name.lower()
    if any(tag in name for tag in ("fake", "tamp", "forge", "attack")):
        return 1
    return 0


def _mask_all_zero(path: Path) -> bool:
    try:
        import numpy as np
        from PIL import Image

        with Image.open(path) as im:
            arr = np.asarray(im.convert("L"))
        return bool(arr.max() == 0)
    except Exception:  # noqa: BLE001
        return False
