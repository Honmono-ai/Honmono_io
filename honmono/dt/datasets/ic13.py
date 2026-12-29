"""Tampered-IC13 / TPIC-13 — scene-text tampering."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from honmono.core.lanes import Lane
from honmono.dt.datasets.base import (
    DatasetLoader,
    is_mask_path,
    list_images,
    mask_is_all_zero,
    sibling_mask,
)
from honmono.dt.datasets.types import Domain, ForgerySample, Split


class TamperedIc13Loader(DatasetLoader):
    name = "tampered_ic13"
    domain = Domain.SCENE_TEXT
    default_lane = Lane.PHOTO

    def iter_samples(self, split: Split = Split.TRAIN) -> Iterable[ForgerySample]:
        assert self.root is not None
        root = self._split_root(split)
        class_found = False
        for label, names in (
            (0, ("authentic", "real", "untampered", "bonafide")),
            (1, ("tampered", "fake", "forged", "attack")),
        ):
            for name in names:
                folder = root / name
                if not folder.is_dir():
                    continue
                class_found = True
                for img in list_images(folder):
                    if is_mask_path(img, root=root):
                        continue
                    mask = sibling_mask(img) if label == 1 else None
                    yield ForgerySample(
                        image=img,
                        label=label,
                        mask=mask,
                        dataset=self.name,
                        domain=self.domain,
                        lane=self.default_lane,
                        family="text_edit" if label else "authentic",
                        split=split,
                        sample_id=img.stem,
                    )
        if class_found:
            return

        images = next(
            (root / d for d in ("images", "JPEGImages", "img") if (root / d).is_dir()),
            root,
        )
        masks = next(
            (root / d for d in ("masks", "mask", "SegmentationClass", "gt") if (root / d).is_dir()),
            None,
        )
        for img in list_images(images):
            if is_mask_path(img, root=root):
                continue
            if masks is not None and (masks == img.parent or masks in img.parents):
                continue
            mask = sibling_mask(img, [masks] if masks is not None else None)
            if mask is not None and mask_is_all_zero(mask):
                mask = None
            label = 1 if mask is not None else 0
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
        if split == Split.TRAIN and (self.root / "test").is_dir():
            return self.root / "test"
        return self.root
