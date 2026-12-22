"""The metric formulas, each small enough to check by hand (tests/test_metrics.py).

Spec, "Scoring details to implement exactly":
  * threshold 0.5 on p_fake: an item is called fake when p_fake >= 0.5
  * correctness is max(0, MCC). A coin flip scores 0 on that factor. An inverted
    detector scores 0, not a negative that could be averaged away.
  * calibration = max(0, 1 - Brier / 0.25)
  * slice score = sqrt(rescaled MCC * calibration)
  * location: IoU of the predicted mask at 0.5 and the true edited region
  * false alarm rate: share of real items with p_fake >= 0.5
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np

from honmono.core.constants import BRIER_REFERENCE, THRESHOLD


def _arrays(labels: Sequence[int], probs: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    if y.shape != p.shape or y.ndim != 1:
        raise ValueError("labels and probabilities must be equal length vectors")
    return y, p


def confusion(
    labels: Sequence[int], probs: Sequence[float], threshold: float = THRESHOLD
) -> tuple[int, int, int, int]:
    """(true positives, false positives, true negatives, false negatives); fake is positive."""
    y, p = _arrays(labels, probs)
    called = p >= threshold
    tp = int(np.sum(called & (y == 1)))
    fp = int(np.sum(called & (y == 0)))
    tn = int(np.sum(~called & (y == 0)))
    fn = int(np.sum(~called & (y == 1)))
    return tp, fp, tn, fn


def mcc(labels: Sequence[int], probs: Sequence[float], threshold: float = THRESHOLD) -> float:
    """Matthews correlation; 0 when undefined (e.g. everything called one class)."""
    tp, fp, tn, fn = confusion(labels, probs, threshold)
    denominator = math.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    if denominator == 0.0:
        return 0.0
    return (tp * tn - fp * fn) / denominator


def rescaled_mcc(labels: Sequence[int], probs: Sequence[float]) -> float:
    """Correctness on 0..1. Guessing and inverted calls both score 0."""
    return max(0.0, mcc(labels, probs))


def brier(labels: Sequence[int], probs: Sequence[float]) -> float:
    y, p = _arrays(labels, probs)
    if y.size == 0:
        return 0.0
    return float(np.mean((p - y) ** 2))


def calibration(labels: Sequence[int], probs: Sequence[float]) -> float:
    return max(0.0, 1.0 - brier(labels, probs) / BRIER_REFERENCE)


@dataclass(frozen=True, slots=True)
class SliceScore:
    n: int
    mcc: float
    mcc_rescaled: float
    brier: float
    calibration: float
    score: float

    def to_dict(self) -> dict[str, float]:
        return {k: round(v, 6) if isinstance(v, float) else v for k, v in asdict(self).items()}


def slice_score(labels: Sequence[int], probs: Sequence[float]) -> SliceScore:
    m = mcc(labels, probs)
    rescaled = max(0.0, m)
    b = brier(labels, probs)
    cal = max(0.0, 1.0 - b / BRIER_REFERENCE)
    return SliceScore(len(labels), m, rescaled, b, cal, math.sqrt(rescaled * cal))


def false_alarm_rate(labels: Sequence[int], probs: Sequence[float]) -> float:
    y, p = _arrays(labels, probs)
    real = y == 0
    if not np.any(real):
        return 0.0
    return float(np.mean(p[real] >= THRESHOLD))


def mask_iou(predicted: np.ndarray | None, true: np.ndarray) -> float:
    """Pixel IoU of two boolean masks on the same grid; 0 when no mask was given."""
    if predicted is None:
        return 0.0
    if predicted.shape != true.shape:
        raise ValueError(f"mask shapes differ: {predicted.shape} vs {true.shape}")
    union = int(np.sum(predicted | true))
    # Empty true + empty pred used to score 1.0 and paid models for predicting
    # nothing when the edit was cropped away (M1). No region → no credit.
    if union == 0:
        return 0.0
    return int(np.sum(predicted & true)) / union


def percentile(values: Sequence[float], q: float) -> float:
    """Linear interpolation percentile (numpy's default), q in [0, 100]."""
    if not len(values):
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def pearson(a: Sequence[float], b: Sequence[float]) -> float:
    """Correlation of two output vectors. Two constant vectors correlate 1 only if equal."""
    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError("vectors must be the same length")
    sx, sy = float(np.std(x)), float(np.std(y))
    if sx == 0.0 or sy == 0.0:
        return 1.0 if np.array_equal(x, y) else 0.0
    return float(np.clip(np.corrcoef(x, y)[0, 1], -1.0, 1.0))
