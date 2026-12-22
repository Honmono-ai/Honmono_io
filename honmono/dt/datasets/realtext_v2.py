"""vankey/RealText-V2 — multilingual document forgery (HF)."""

from __future__ import annotations

from collections.abc import Iterable

from honmono.core.lanes import Lane
from honmono.dt.datasets.base import DatasetLoader, list_images, sibling_mask
from honmono.dt.datasets.types import Domain, ForgerySample, Split


class RealTextV2Loader(DatasetLoader):
    """Expects extracted RealText-V2 tree::

        root/
          train/
            image/part000/…
            mask/part000/…   # forged only
          metadata.parquet   # optional
    """

    name = "realtext_v2"
    domain = Domain.GENERAL_DOC
    default_lane = Lane.DIGITAL

    def iter_samples(self, split: Split = Split.TRAIN) -> Iterable[ForgerySample]:
        assert self.root is not None
        base = self.root / split.value if (self.root / split.value).is_dir() else self.root
        image_root = base / "image" if (base / "image").is_dir() else base
        mask_root = base / "mask" if (base / "mask").is_dir() else base / "masks"
        for img in list_images(image_root):
            # Convention: forged often .jpg, pristine .png — also use mask presence
            mask = sibling_mask(img, [mask_root] if mask_root.is_dir() else None)
            # Try parallel mask path preserving partXXX/
            if mask is None and mask_root.is_dir():
                rel = img.relative_to(image_root)
                for name in (f"{img.stem}_mask.png", f"{img.stem}.png"):
                    candidate = mask_root / rel.parent / name
                    if candidate.is_file():
                        mask = candidate
                        break
            label = 1 if mask is not None else 0
            name = img.name.lower()
            if ("black" in name or img.suffix.lower() in {".jpg", ".jpeg"}) and mask is not None:
                label = 1
            if "white" in str(img.parent).lower() or "pristine" in name:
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
