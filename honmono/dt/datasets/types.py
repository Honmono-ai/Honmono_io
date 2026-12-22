"""Unified sample schema for document-forgery corpora."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from honmono.core.lanes import Lane


class Domain(str, Enum):
    """Capture / document domain for multi-corpus training."""

    BANKING = "banking"  # receipts, invoices, statements
    ACADEMIC = "academic"  # papers, forms, exam sheets
    IDENTITY = "identity"  # ID cards, passports (incl. fantasy templates)
    SCENE_TEXT = "scene_text"  # IC13-style scene text
    GENERAL_DOC = "general_doc"  # mixed office docs
    UNKNOWN = "unknown"


class Split(str, Enum):
    TRAIN = "train"
    VAL = "val"
    TEST = "test"
    HOLDOUT = "holdout"  # owner-only; never assigned to miners


@dataclass(frozen=True, slots=True)
class ForgerySample:
    """One page (or crop) with binary forge label and optional edit mask."""

    image: Path
    label: int  # 0 authentic, 1 forged
    mask: Path | None = None
    dataset: str = ""
    domain: Domain = Domain.UNKNOWN
    lane: Lane | None = None
    family: str = ""  # copy_move, splice, text_edit, face_swap, …
    split: Split = Split.TRAIN
    sample_id: str = ""

    def to_train_item(self):
        from honmono.starter.common import TrainItem

        return TrainItem(self.image, int(self.label), self.mask)
