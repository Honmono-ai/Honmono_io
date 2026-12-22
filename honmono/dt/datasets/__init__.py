"""Real document-forgery corpora for DT (Hugging Face primary)."""

from __future__ import annotations

from honmono.dt.datasets.hf_catalog import HF_CORPORA
from honmono.dt.datasets.hf_pull import pull_all, pull_corpus
from honmono.dt.datasets.registry import (
    LANE_CORPORA,
    available_datasets,
    build_loaders,
    load_corpus,
    load_mixed,
    prefer_real_data,
    status_report,
)
from honmono.dt.datasets.types import Domain, ForgerySample, Split

__all__ = [
    "Domain",
    "ForgerySample",
    "HF_CORPORA",
    "LANE_CORPORA",
    "Split",
    "available_datasets",
    "build_loaders",
    "load_corpus",
    "load_mixed",
    "prefer_real_data",
    "pull_all",
    "pull_corpus",
    "status_report",
]
