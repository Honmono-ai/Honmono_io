"""Tampered-IC13 / TPIC-13 — scene-text tampering."""

from __future__ import annotations

from collections.abc import Iterable

from honmono.core.lanes import Lane
from honmono.dt.datasets.base import DatasetLoader, list_images, sibling_mask
from honmono.dt.datasets.types import Domain, ForgerySample, Split


class TamperedIc13Loader(DatasetLoader):
    name = "tampered_ic13"
    domain = Domain.SCENE_TEXT
    default_lane = Lane.PHOTO

    def iter_samples(self, split: Split = Split.TRAIN) -> Iterable[ForgerySample]:
        assert self.root is not None
        root = self.root / split.value if (self.root / split.value).is_dir() else self.root
        for label, names in (
            (0, ("authentic", "real", "untampered")),
            (1, ("tampered", "fake", "forged")),
        ):
            for name in names:
                folder = root / name
                if not folder.is_dir():
                    continue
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
        # Flat image+mask pairs
        if not any((root / n).is_dir() for n in ("authentic", "real", "tampered", "fake")):
            masks = root / "masks" if (root / "masks").is_dir() else None
            for img in list_images(root):
                if masks and masks in img.parents:
                    continue
                mask = sibling_mask(img, [masks] if masks else None)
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
