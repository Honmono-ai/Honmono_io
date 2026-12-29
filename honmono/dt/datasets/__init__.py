"""Real document-forgery corpora for DT (Hugging Face primary)."""

from __future__ import annotations

from honmono.dt.datasets.hf_catalog import HF_CORPORA
from honmono.dt.datasets.hf_pull import pull_all, pull_corpus
from honmono.dt.datasets.registry import (
    DATASET_EXPECTED_SAMPLES,
    DATASET_MIN_SAMPLES,
    LANE_CORPORA,
    REQUIRED_LANE_CORPORA,
    available_datasets,
    build_loaders,
    dataset_fingerprint,
    dataset_size_report,
    load_corpus,
    load_mixed,
    min_samples_for_dataset,
    missing_datasets_for_lane,
    prefer_real_data,
    required_datasets_for_lane,
    status_report,
)
from honmono.dt.datasets.types import Domain, ForgerySample, Split

__all__ = [
    "DATASET_EXPECTED_SAMPLES",
    "DATASET_MIN_SAMPLES",
    "Domain",
    "ForgerySample",
    "HF_CORPORA",
    "LANE_CORPORA",
    "REQUIRED_LANE_CORPORA",
    "Split",
    "available_datasets",
    "build_loaders",
    "dataset_fingerprint",
    "dataset_size_report",
    "load_corpus",
    "load_mixed",
    "min_samples_for_dataset",
    "missing_datasets_for_lane",
    "prefer_real_data",
    "pull_all",
    "pull_corpus",
    "required_datasets_for_lane",
    "status_report",
]
