"""Scam-AI AIForge-Doc (v1/v2) — HF snapshot with authentic/ + masks/."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from honmono.core.lanes import Lane
from honmono.dt.datasets.base import DatasetLoader, list_images
from honmono.dt.datasets.types import Domain, ForgerySample, Split


class AiForgeLoader(DatasetLoader):
    """Layout from ``Scam-AI/AIForge-Doc-v1``::

        root/
          TrainingSet/
            authentic/
            masks/          # forged masks; forged images may sit beside or under forged/
          TestingSet/
            authentic/
            …
    """

    name = "aiforge_doc"
    domain = Domain.BANKING
    default_lane = Lane.SCAN

    def iter_samples(self, split: Split = Split.TRAIN) -> Iterable[ForgerySample]:
        assert self.root is not None
        folder = self._split_dir(split)
        if folder is None:
            return
        auth = folder / "authentic"
        if auth.is_dir():
            for img in list_images(auth):
                yield ForgerySample(
                    image=img,
                    label=0,
                    dataset=self.name,
                    domain=self.domain,
                    lane=self.default_lane,
                    family="authentic",
                    split=split,
                    sample_id=img.stem,
                )
        masks = folder / "masks"
        forged_dirs = [
            folder / name
            for name in ("images", "forged", "tampered")
            if (folder / name).is_dir()
        ]
        if masks.is_dir():
            for mask in list_images(masks):
                img = self._find_forged_image(folder, mask.stem, forged_dirs)
                if img is None:
                    continue
                yield ForgerySample(
                    image=img,
                    label=1,
                    mask=mask,
                    dataset=self.name,
                    domain=self.domain,
                    lane=self.default_lane,
                    family="ai_edit",
                    split=split,
                    sample_id=mask.stem,
                )

    def _split_dir(self, split: Split) -> Path | None:
        assert self.root is not None
        mapping = {
            Split.TRAIN: ("TrainingSet", "train"),
            Split.VAL: ("val", "Val"),
            Split.TEST: ("TestingSet", "test"),
            Split.HOLDOUT: ("holdout", "TestingSet"),
        }
        for name in mapping[split]:
            path = self.root / name
            if path.is_dir():
                return path
        return self.root if self.root.is_dir() else None

    @staticmethod
    def _find_forged_image(folder: Path, stem: str, forged_dirs: list[Path]) -> Path | None:
        for base in [*forged_dirs, folder]:
            for ext in (".png", ".jpg", ".jpeg"):
                candidate = base / f"{stem}{ext}"
                if candidate.is_file():
                    return candidate
        # Some releases only ship authentic + masks; skip if image missing.
        return None
