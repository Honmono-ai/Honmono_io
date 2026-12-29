"""T-SROIE / Tampered SROIE — receipt domain (banking-adjacent)."""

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


class TSroieLoader(DatasetLoader):
    """Flexible receipt layout::

        root/
          images/ or JPEGImages/ or flat
          masks/ or SegmentationClass/ (optional)
          authentic/ + tampered/   (optional class folders)
    """

    name = "t_sroie"
    domain = Domain.BANKING
    default_lane = Lane.SCAN

    def iter_samples(self, split: Split = Split.TRAIN) -> Iterable[ForgerySample]:
        assert self.root is not None
        root = self._split_root(split)
        classed = list(self._from_class_folders(root, split))
        if classed:
            yield from classed
            return

        images_dir = next(
            (root / d for d in ("images", "JPEGImages", "img") if (root / d).is_dir()),
            root,
        )
        masks_dir = next(
            (root / d for d in ("masks", "SegmentationClass", "gt") if (root / d).is_dir()),
            None,
        )
        for img in list_images(images_dir):
            if is_mask_path(img, root=root):
                continue
            if masks_dir is not None and (masks_dir == img.parent or masks_dir in img.parents):
                continue
            mask = sibling_mask(img, [masks_dir] if masks_dir else None)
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

    def _from_class_folders(self, root: Path, split: Split) -> Iterable[ForgerySample]:
        mapping = (
            (0, ("authentic", "real", "genuine", "bonafide")),
            (1, ("tampered", "fake", "forged", "attack")),
        )
        found = False
        for label, names in mapping:
            for name in names:
                folder = root / name
                if not folder.is_dir():
                    continue
                found = True
                for img in list_images(folder):
                    yield ForgerySample(
                        image=img,
                        label=label,
                        mask=sibling_mask(img) if label == 1 else None,
                        dataset=self.name,
                        domain=self.domain,
                        lane=self.default_lane,
                        family="text_edit" if label else "authentic",
                        split=split,
                        sample_id=img.stem,
                    )
        if not found:
            return

    def _split_root(self, split: Split) -> Path:
        assert self.root is not None
        for name in (split.value, split.value.capitalize()):
            candidate = self.root / name
            if candidate.is_dir():
                return candidate
        if split == Split.TRAIN and (self.root / "test").is_dir():
            return self.root / "test"
        return self.root
