"""vankey/RealText-V2 — multilingual document forgery (HF)."""

from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path

from honmono.core.lanes import Lane
from honmono.dt.datasets.base import (
    DatasetLoader,
    is_mask_path,
    list_images,
    mask_is_all_zero,
    resolve_split_dir,
    sibling_mask,
)
from honmono.dt.datasets.types import Domain, ForgerySample, Split


def _build_mask_index(mask_root: Path | None) -> dict[str, Path]:
    """Index all mask files recursively across ALL ``partXXX`` folders by image stem.

    RealText-V2 packs images into ``part000..part013`` (14 dirs) while packing masks
    sequentially into ``part000..part007`` (8 dirs), so image part numbers do NOT
    match mask part numbers after ``part001``.
    """
    if mask_root is None or not mask_root.is_dir():
        return {}
    index: dict[str, Path] = {}
    for path in list_images(mask_root):
        stem = path.stem
        index[stem] = path
        if stem.endswith("_mask"):
            index[stem[:-5]] = path
        elif stem.endswith(".mask"):
            index[stem[:-5]] = path
    return index


def _load_metadata_labels(root: Path) -> dict[str, int]:
    """Read optional ``metadata.csv`` ground-truth labels (``black``=1, ``white``=0)."""
    meta_csv = root / "metadata.csv"
    if not meta_csv.is_file():
        return {}
    labels: dict[str, int] = {}
    try:
        with meta_csv.open("r", encoding="utf-8", errors="ignore", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                sid = str(row.get("sample_id") or "").strip()
                img_file = str(row.get("image_file") or "").strip()
                kind = str(row.get("type") or "").strip().lower()
                has_mask = str(row.get("has_mask") or "").strip().lower()
                if kind == "black" or has_mask == "true":
                    lbl = 1
                elif kind == "white" or has_mask == "false":
                    lbl = 0
                else:
                    continue
                if sid:
                    labels[sid] = lbl
                if img_file:
                    labels[Path(img_file).stem] = lbl
    except Exception:  # noqa: BLE001
        return {}
    return labels


class RealTextV2Loader(DatasetLoader):
    """Expects extracted RealText-V2 tree::

        root/
          train/
            image/part000..part013/…
            mask/part000..part007/…   # forged only (different part numbers from image/)
          metadata.csv / metadata.parquet
    """

    name = "realtext_v2"
    domain = Domain.GENERAL_DOC
    default_lane = Lane.DIGITAL

    def iter_samples(self, split: Split = Split.TRAIN) -> Iterable[ForgerySample]:
        assert self.root is not None
        base = resolve_split_dir(self.root, split)
        if base is None:
            return
        image_root = base / "image" if (base / "image").is_dir() else (
            base / "images" if (base / "images").is_dir() else base
        )
        mask_root = base / "mask" if (base / "mask").is_dir() else base / "masks"
        mask_index = _build_mask_index(mask_root if mask_root.is_dir() else None)
        meta_labels = _load_metadata_labels(self.root)
        if not meta_labels and base != self.root:
            meta_labels = _load_metadata_labels(base)

        for img in list_images(image_root):
            if is_mask_path(img, root=image_root):
                continue
            mask = mask_index.get(img.stem)
            if mask is None:
                mask = sibling_mask(img, [mask_root] if mask_root.is_dir() else None)

            if img.stem in meta_labels:
                # metadata.csv already provides authoritative ground-truth labels:
                # skip opening thousands of 6-MP mask images to check for all-zero.
                label = int(meta_labels[img.stem])
                if label == 0:
                    mask = None
            else:
                if mask is not None and mask_is_all_zero(mask):
                    mask = None
                if mask is not None:
                    label = 1
                else:
                    parent_low = str(img.parent).lower()
                    name_low = img.name.lower()
                    if "white" in parent_low or "pristine" in name_low or "authentic" in parent_low:
                        label = 0
                    elif "black" in parent_low or "forged" in parent_low or "tampered" in parent_low:
                        label = 1
                    elif split == Split.TRAIN and not meta_labels:
                        # Minimal train fixtures without metadata.csv keep maskless train pages as authentic.
                        label = 0
                    else:
                        # Unlabeled splits (e.g. RealText-V2 test/) have no published labels -> skip!
                        continue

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
