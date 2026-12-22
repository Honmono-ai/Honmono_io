"""FantasyID — fantasy ID cards under phone/scanner capture (identity lane)."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from honmono.core.lanes import Lane
from honmono.dt.datasets.base import DatasetLoader, list_images, sibling_mask
from honmono.dt.datasets.types import Domain, ForgerySample, Split


class FantasyIdLoader(DatasetLoader):
    """Zenodo / FantasyID-style layout::

        root/
          train/|test/
            bonafide/|authentic/|real/
            attack/|fake/|forged/
              face_swap/|text/|…   (optional family subfolders)
    """

    name = "fantasyid"
    domain = Domain.IDENTITY
    default_lane = Lane.PHOTO

    def iter_samples(self, split: Split = Split.TRAIN) -> Iterable[ForgerySample]:
        assert self.root is not None
        roots = self._candidate_roots(split)
        for root in roots:
            yield from self._walk_split(root, split)

    def _candidate_roots(self, split: Split) -> list[Path]:
        assert self.root is not None
        for name in (split.value, "Train" if split == Split.TRAIN else split.value.title()):
            path = self.root / name
            if path.is_dir():
                return [path]
        return [self.root]

    def _walk_split(self, root: Path, split: Split) -> Iterable[ForgerySample]:
        auth_names = ("bonafide", "authentic", "real", "genuine", "pristine")
        fake_names = ("attack", "fake", "forged", "tampered", "fraud")
        for name in auth_names:
            folder = root / name
            if not folder.is_dir():
                continue
            for img in list_images(folder):
                yield ForgerySample(
                    image=img,
                    label=0,
                    dataset=self.name,
                    domain=self.domain,
                    lane=self._lane_from_path(img),
                    family="authentic",
                    split=split,
                    sample_id=img.stem,
                )
        for name in fake_names:
            folder = root / name
            if not folder.is_dir():
                continue
            for img in list_images(folder):
                family = img.parent.name if img.parent != folder else "attack"
                if family in fake_names:
                    family = "attack"
                yield ForgerySample(
                    image=img,
                    label=1,
                    mask=sibling_mask(img),
                    dataset=self.name,
                    domain=self.domain,
                    lane=self._lane_from_path(img),
                    family=family,
                    split=split,
                    sample_id=img.stem,
                )

    @staticmethod
    def _lane_from_path(path: Path) -> Lane:
        text = str(path).lower()
        if "scan" in text:
            return Lane.SCAN
        if "phone" in text or "photo" in text or "mobile" in text:
            return Lane.PHOTO
        return Lane.PHOTO
