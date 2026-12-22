"""Sandbox item result type (shared with the runner). Exam lane scoring removed."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class ItemResult:
    """What came back for one item. ``p_fake`` is None when the item failed."""

    id: str
    p_fake: float | None
    mask: np.ndarray | None = None
    source: str | None = None
    seconds: float | None = None
    error: str | None = None
