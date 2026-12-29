"""Kriyam TamperFlow — Indian ID/invoice/medical docs across compression tiers (HF)."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from honmono.core.lanes import Lane
from honmono.dt.datasets.base import DatasetLoader, list_images, sibling_mask
from honmono.dt.datasets.types import Domain, ForgerySample, Split


class TamperFlowLoader(DatasetLoader):
    """Expects extracted ``kriyam-ai/kriyam-tamperflow`` tree::

        root/
          metadata.jsonl
          images/kriyam_0001_C0.png
          annotations/kriyam_0001.json   (optional region bboxes)
          masks/                         (optional pixel masks)

    Also supports class-folder fallback (``authentic/`` + ``forged/``|``tampered/``).
    """

    name = "tamperflow"
    domain = Domain.BANKING
    default_lane = Lane.SCAN

    def iter_samples(self, split: Split = Split.TRAIN) -> Iterable[ForgerySample]:
        assert self.root is not None
        split_dir = self.root / split.value
        base = split_dir if split_dir.is_dir() else self.root

        meta_path = base / "metadata.jsonl"
        if not meta_path.is_file() and base != self.root:
            meta_path = self.root / "metadata.jsonl"
        if meta_path.is_file():
            yield from self._from_metadata_jsonl(meta_path, split)
            return

        yield from self._from_class_folders(base, split)

    def _from_metadata_jsonl(
        self, meta_path: Path, split: Split,
    ) -> Iterable[ForgerySample]:
        root = meta_path.parent
        mask_dirs = [d for d in (root / "masks", root / "mask") if d.is_dir()]
        for raw_line in meta_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            rel = str(entry.get("file_name") or "").strip()
            if not rel:
                continue
            img = root / rel
            if not img.is_file():
                continue
            raw_auth = entry.get("is_authentic", False)
            if isinstance(raw_auth, str):
                is_auth = raw_auth.strip().lower() in {"1", "true", "yes"}
            else:
                is_auth = bool(raw_auth)
            label = 0 if is_auth else 1
            tamper_types = entry.get("tamper_types") or []
            if isinstance(tamper_types, list) and tamper_types:
                family = str(tamper_types[0])
            else:
                family = "authentic" if label == 0 else "tampered"
            doc_id = str(entry.get("id") or img.stem).strip()
            tier = str(entry.get("tier") or "").strip()
            sample_id = f"{doc_id}_{tier}".strip("_") if tier else doc_id
            mask = sibling_mask(img, mask_dirs) if label == 1 else None
            yield ForgerySample(
                image=img,
                label=label,
                mask=mask,
                dataset=self.name,
                domain=self.domain,
                lane=self.default_lane,
                family=family,
                split=split,
                sample_id=sample_id,
            )

    def _from_class_folders(
        self, root: Path, split: Split,
    ) -> Iterable[ForgerySample]:
        mapping = (
            (0, ("authentic", "real", "genuine", "bonafide")),
            (1, ("forged", "tampered", "fake", "attack")),
        )
        mask_dirs = [d for d in (root / "masks", root / "mask") if d.is_dir()]
        for label, names in mapping:
            for name in names:
                folder = root / name
                if not folder.is_dir():
                    continue
                for img in list_images(folder):
                    yield ForgerySample(
                        image=img,
                        label=label,
                        mask=sibling_mask(img, mask_dirs) if label == 1 else None,
                        dataset=self.name,
                        domain=self.domain,
                        lane=self.default_lane,
                        family="tampered" if label else "authentic",
                        split=split,
                        sample_id=img.stem,
                    )
