"""OSTF — cross-domain Doc Protocol test set."""

from __future__ import annotations

from collections.abc import Iterable

from honmono.core.lanes import Lane
from honmono.dt.datasets.base import DatasetLoader, list_images, sibling_mask
from honmono.dt.datasets.types import Domain, ForgerySample, Split


class OstfLoader(DatasetLoader):
    name = "ostf"
    domain = Domain.GENERAL_DOC
    default_lane = Lane.DIGITAL

    def iter_samples(self, split: Split = Split.TRAIN) -> Iterable[ForgerySample]:
        assert self.root is not None
        # OSTF is typically eval-only; still allow train if files present.
        root = self.root / split.value if (self.root / split.value).is_dir() else self.root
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
