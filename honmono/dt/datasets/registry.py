"""Discover and mix real forgery corpora from env / HF-pulled data root."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Sequence
from pathlib import Path

from honmono.core.constants import MAINNET_NETUID, NETUID
from honmono.core.lanes import Lane
from honmono.dt.datasets.aiforge import AiForgeLoader
from honmono.dt.datasets.base import DatasetLoader, env_root
from honmono.dt.datasets.commercial import CommercialCorpusLoader
from honmono.dt.datasets.fantasyid import FantasyIdLoader
from honmono.dt.datasets.hf_catalog import (
    HF_CORPORA,
    corpus_commercial_ok,
    corpus_license,
)
from honmono.dt.datasets.ic13 import TamperedIc13Loader
from honmono.dt.datasets.ostf import OstfLoader
from honmono.dt.datasets.realtext_v2 import RealTextV2Loader
from honmono.dt.datasets.rtm import RtmLoader
from honmono.dt.datasets.tamperflow import TamperFlowLoader
from honmono.dt.datasets.tsroie import TSroieLoader
from honmono.dt.datasets.types import Domain, ForgerySample, Split

# Env override per corpus, else ``HONMONO_DATA_ROOT/<subdir>``.
_CORPUS_ENV: dict[str, tuple[str, type[DatasetLoader] | None, str]] = {
    "commercial_scan": ("HONMONO_DS_COMMERCIAL", None, "commercial"),
    "commercial_photo": ("HONMONO_DS_COMMERCIAL", None, "commercial"),
    "commercial_digital": ("HONMONO_DS_COMMERCIAL", None, "commercial"),
    "rtm": ("HONMONO_DS_RTM", RtmLoader, "rtm"),
    "t_sroie": ("HONMONO_DS_T_SROIE", TSroieLoader, "t_sroie"),
    "fantasyid": ("HONMONO_DS_FANTASYID", FantasyIdLoader, "fantasyid"),
    "tampered_ic13": ("HONMONO_DS_IC13", TamperedIc13Loader, "tampered_ic13"),
    "ostf": ("HONMONO_DS_OSTF", OstfLoader, "ostf"),
    "aiforge_doc": ("HONMONO_DS_AIFORGE", AiForgeLoader, "aiforge_doc"),
    "aiforge_doc_v2": ("HONMONO_DS_AIFORGE_V2", AiForgeLoader, "aiforge_doc_v2"),
    "realtext_v2": ("HONMONO_DS_REALTEXT_V2", RealTextV2Loader, "realtext_v2"),
    "tamperflow": ("HONMONO_DS_TAMPERFLOW", TamperFlowLoader, "tamperflow"),
}

# All supported corpora per lane (commercially cleared first, then HF packs).
LANE_CORPORA: dict[Lane, tuple[str, ...]] = {
    Lane.SCAN: (
        "commercial_scan",
        "fantasyid",
        "aiforge_doc",
        "aiforge_doc_v2",
        "t_sroie",
        "rtm",
        "tamperflow",
    ),
    Lane.PHOTO: (
        "commercial_photo",
        "fantasyid",
        "tampered_ic13",
        "rtm",
        "realtext_v2",
    ),
    Lane.DIGITAL: (
        "commercial_digital",
        "realtext_v2",
        "rtm",
        "ostf",
        "aiforge_doc",
    ),
}

# Required self-service datasets per lane (all downloadable via HF or generated locally).
# Note: ``fantasyid`` is restricted on Zenodo (manual researcher approval), so it is loaded
# whenever mounted locally and only required if HONMONO_DT_REQUIRE_FANTASYID=1.
REQUIRED_LANE_CORPORA: dict[Lane, tuple[str, ...]] = {
    Lane.SCAN: (
        "commercial_scan",
        "aiforge_doc",
        "aiforge_doc_v2",
        "t_sroie",
        "rtm",
        "tamperflow",
    ),
    Lane.PHOTO: (
        "commercial_photo",
        "tampered_ic13",
        "rtm",
        "realtext_v2",
    ),
    Lane.DIGITAL: (
        "commercial_digital",
        "realtext_v2",
        "rtm",
        "ostf",
        "aiforge_doc",
    ),
}

DOMAIN_LANE: dict[Domain, Lane] = {
    Domain.BANKING: Lane.SCAN,
    Domain.ACADEMIC: Lane.DIGITAL,
    Domain.IDENTITY: Lane.PHOTO,
    Domain.SCENE_TEXT: Lane.PHOTO,
    Domain.GENERAL_DOC: Lane.DIGITAL,
    Domain.UNKNOWN: Lane.DIGITAL,
}


# Exact upstream train-split reference sizes (verified from HF/Doc-Protocol manifests).
DATASET_EXPECTED_SAMPLES: dict[str, int] = {
    "commercial_scan": 128,
    "commercial_photo": 128,
    "commercial_digital": 128,
    "aiforge_doc": 6378,
    "aiforge_doc_v2": 2453,
    "realtext_v2": 13500,
    "tamperflow": 2307,
    "t_sroie": 2747,
    "ostf": 639,
    "tampered_ic13": 639,
    "rtm": 13979,
    "fantasyid": 128,
}

# Enforced minimum sample counts per dataset (~75-80% of upstream train split size to
# allow minor corrupt-image skips while strictly blocking --smoke and fake 5-image folders).
DATASET_MIN_SAMPLES: dict[str, int] = {
    "commercial_scan": 100,
    "commercial_photo": 100,
    "commercial_digital": 100,
    "aiforge_doc": 5000,
    "aiforge_doc_v2": 2000,
    "realtext_v2": 10000,
    "tamperflow": 1800,
    "t_sroie": 1200,
    "ostf": 500,
    "tampered_ic13": 450,
    "rtm": 10000,
    "fantasyid": 100,
}


def allow_small_datasets_enabled() -> bool:
    """True only in CI/dev fixtures via ``HONMONO_DT_ALLOW_SMALL_DATASETS=1``."""
    return os.environ.get("HONMONO_DT_ALLOW_SMALL_DATASETS", "").strip().lower() in {
        "1", "true", "yes", "on",
    }


def min_samples_for_dataset(name: str) -> int:
    """Return the enforced minimum sample count for corpus ``name``."""
    if allow_small_datasets_enabled():
        return 1
    return int(DATASET_MIN_SAMPLES.get(str(name).strip().lower(), 1))


def dataset_fingerprint(samples: Sequence[ForgerySample]) -> str:
    """Deterministic SHA-256 fingerprint over sorted unique sample IDs + labels."""
    h = hashlib.sha256()
    seen: set[str] = set()
    for s in sorted(samples, key=lambda x: (x.sample_id, int(x.label), str(x.image.name))):
        key = f"{s.sample_id}:{int(s.label)}:{s.image.name}"
        if key in seen:
            continue
        seen.add(key)
        h.update(key.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:16]


def dataset_size_report(
    lane: Lane | str,
    *,
    split: Split = Split.TRAIN,
    commercial_only: bool | None = None,
) -> dict[str, dict[str, object]]:
    """Inspect loaded sample counts vs required minimums for every dataset in ``lane``."""
    lane_obj = Lane.parse(lane)
    strict = commercial_only_enabled() if commercial_only is None else bool(commercial_only)
    required = set(required_datasets_for_lane(lane_obj, commercial_only=strict))
    names = list(LANE_CORPORA.get(lane_obj, ()))
    if strict:
        names = [n for n in names if corpus_commercial_ok(n)]
    out: dict[str, dict[str, object]] = {}
    for name in names:
        samples = load_corpus(name, split)
        count = len(samples)
        min_req = min_samples_for_dataset(name)
        n_auth = sum(1 for s in samples if int(s.label) == 0)
        n_forged = sum(1 for s in samples if int(s.label) == 1)
        out[name] = {
            "required": name in required,
            "loaded_samples": count,
            "min_samples": min_req,
            "expected_samples": int(DATASET_EXPECTED_SAMPLES.get(name, min_req)),
            "authentic": n_auth,
            "forged": n_forged,
            "ok": count >= min_req,
            "fingerprint": dataset_fingerprint(samples) if count else "",
        }
    return out


def commercial_only_enabled() -> bool:
    """True only when explicitly enabled via ``HONMONO_DT_COMMERCIAL_ONLY=1``.

    Defaults to ``False`` (0) so all lane corpora are considered and trained on.
    """
    raw = os.environ.get("HONMONO_DT_COMMERCIAL_ONLY", "").strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    return False


def required_datasets_for_lane(
    lane: Lane | str,
    *,
    commercial_only: bool | None = None,
) -> tuple[str, ...]:
    """Return every required dataset name a miner must train on for ``lane``."""
    lane_obj = Lane.parse(lane)
    strict = commercial_only_enabled() if commercial_only is None else bool(commercial_only)
    req_fantasy = os.environ.get("HONMONO_DT_REQUIRE_FANTASYID", "").strip().lower() in {
        "1", "true", "yes", "on",
    }
    base = list(
        LANE_CORPORA.get(lane_obj, ())
        if req_fantasy
        else REQUIRED_LANE_CORPORA.get(lane_obj, ())
    )
    if strict:
        base = [n for n in base if corpus_commercial_ok(n)]
    return tuple(base)


def missing_datasets_for_lane(
    lane: Lane | str,
    *,
    commercial_only: bool | None = None,
) -> list[str]:
    """Return required datasets for ``lane`` that are not currently mounted locally."""
    mounted = set(available_datasets(commercial_only=commercial_only))
    return [
        name
        for name in required_datasets_for_lane(lane, commercial_only=commercial_only)
        if name not in mounted
    ]


def data_root() -> Path | None:
    return env_root("HONMONO_DATA_ROOT")


def resolve_corpus_root(name: str) -> Path | None:
    meta = _CORPUS_ENV.get(name)
    if meta is None:
        return None
    env_name, _cls, subdir = meta
    explicit = env_root(env_name)
    if explicit is not None:
        if name.startswith("commercial_"):
            lane_sub = explicit / name.removeprefix("commercial_")
            return explicit if lane_sub.is_dir() else None
        return explicit
    root = data_root()
    if root is None:
        return None
    path = root / subdir
    if name.startswith("commercial_"):
        lane_sub = path / name.removeprefix("commercial_")
        return path if lane_sub.is_dir() else None
    return path if path.is_dir() else None


def build_loaders() -> dict[str, DatasetLoader]:
    out: dict[str, DatasetLoader] = {}
    for name, (_env, cls, _sub) in _CORPUS_ENV.items():
        root = resolve_corpus_root(name)
        if name.startswith("commercial_"):
            lane_obj = Lane.parse(name.removeprefix("commercial_"))
            out[name] = CommercialCorpusLoader(root, lane=lane_obj)
        elif cls is not None:
            loader = cls(root)
            loader.name = name
            out[name] = loader
    return out


def available_datasets(*, commercial_only: bool | None = None) -> list[str]:
    strict = commercial_only_enabled() if commercial_only is None else bool(commercial_only)
    out = [name for name, loader in build_loaders().items() if loader.available]
    if strict:
        return [name for name in out if corpus_commercial_ok(name)]
    return out


def noncommercial_mounted() -> list[tuple[str, str]]:
    """Return ``[(corpus_name, license)]`` for mounted non-commercial packs (D13)."""
    mounted = [name for name, loader in build_loaders().items() if loader.available]
    return [
        (name, corpus_license(name))
        for name in mounted
        if not corpus_commercial_ok(name)
    ]


def load_corpus(name: str, split: Split = Split.TRAIN) -> list[ForgerySample]:
    loaders = build_loaders()
    loader = loaders.get(name)
    if loader is None or not loader.available:
        return []
    return loader.load(split)


def load_mixed(
    *,
    lane: Lane | None = None,
    split: Split = Split.TRAIN,
    corpora: Sequence[str] | None = None,
    domains: Sequence[Domain] | None = None,
    commercial_only: bool | None = None,
) -> list[ForgerySample]:
    strict = commercial_only_enabled() if commercial_only is None else bool(commercial_only)
    names = list(corpora) if corpora is not None else list(_CORPUS_ENV)
    if lane is not None and corpora is None:
        names = list(LANE_CORPORA.get(Lane.parse(lane), names))
    if strict:
        names = [n for n in names if corpus_commercial_ok(n)]
    samples: list[ForgerySample] = []
    seen: set[str] = set()
    for name in names:
        for sample in load_corpus(name, split):
            try:
                key = f"{sample.dataset}:{sample.image.resolve()}"
            except OSError:
                key = f"{sample.dataset}:{sample.image}"
            if key in seen:
                continue
            if domains is not None and sample.domain not in domains:
                continue
            seen.add(key)
            samples.append(sample)
    return samples


def status_report() -> dict[str, object]:
    loaders = build_loaders()
    strict = commercial_only_enabled()
    return {
        "data_root": str(data_root()) if data_root() else None,
        "commercial_only": strict,
        "available": available_datasets(commercial_only=strict),
        "required_by_lane": {
            ln.value: list(required_datasets_for_lane(ln, commercial_only=strict))
            for ln in Lane
        },
        "missing_by_lane": {
            ln.value: missing_datasets_for_lane(ln, commercial_only=strict)
            for ln in Lane
        },
        "min_samples_by_dataset": {
            name: min_samples_for_dataset(name) for name in _CORPUS_ENV
        },
        "expected_samples_by_dataset": dict(DATASET_EXPECTED_SAMPLES),
        "noncommercial_mounted": [
            {"name": n, "license": lic} for n, lic in noncommercial_mounted()
        ],
        "huggingface": {
            name: {
                "repo_id": c.repo_id,
                "local_subdir": c.local_subdir,
                "description": c.description,
                "license": c.license,
                "commercial_ok": c.commercial_ok,
            }
            for name, c in HF_CORPORA.items()
        },
        "corpora": {
            name: {
                "root": str(loader.root) if loader.root else None,
                "available": loader.available,
                "domain": loader.domain.value,
                "default_lane": loader.default_lane.value if loader.default_lane else None,
                "license": corpus_license(name),
                "commercial_ok": corpus_commercial_ok(name),
            }
            for name, loader in loaders.items()
        },
        "prefer_real": prefer_real_data(),
    }


def prefer_real_data() -> bool:
    flag = (os.environ.get("HONMONO_DT_REQUIRE_REAL_DATA") or "").strip().lower()
    if flag in {"1", "true", "yes", "on"}:
        return True
    return bool(available_datasets())
