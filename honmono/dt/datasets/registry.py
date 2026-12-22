"""Discover and mix real forgery corpora from env / HF-pulled data root."""

from __future__ import annotations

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
}

# Commercially cleared packs come first in every lane (D13).
LANE_CORPORA: dict[Lane, tuple[str, ...]] = {
    Lane.SCAN: (
        "commercial_scan", "fantasyid", "aiforge_doc", "aiforge_doc_v2", "t_sroie", "rtm",
    ),
    Lane.PHOTO: (
        "commercial_photo", "fantasyid", "tampered_ic13", "rtm", "realtext_v2",
    ),
    Lane.DIGITAL: (
        "commercial_digital", "realtext_v2", "rtm", "ostf", "aiforge_doc",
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


def commercial_only_enabled() -> bool:
    """True when non-commercial corpora must be excluded (default True on mainnet 140; D13)."""
    raw = os.environ.get("HONMONO_DT_COMMERCIAL_ONLY", "").strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    env_netuid = os.environ.get("HONMONO_NETUID", "").strip()
    try:
        active_netuid = int(env_netuid) if env_netuid else int(NETUID or 0)
    except ValueError:
        active_netuid = int(NETUID or 0)
    return active_netuid == MAINNET_NETUID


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
            out[name] = cls(root)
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
