"""Hugging Face–only corpus catalog with verified license metadata (D13)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class HfCorpus:
    """One logical Honmono corpus backed by an HF dataset repo."""

    name: str
    repo_id: str
    # Where files land under HONMONO_DATA_ROOT
    local_subdir: str
    domain: str
    lane: str
    # Optional single file inside the repo (zip) vs full snapshot
    zip_file: str | None = None
    # After extract, rename/map nested folders → local_subdir children
    description: str = ""
    # HF gated repos need HF_TOKEN + user acceptance on the hub page
    gated: bool = False
    # Verified license identifier & whether commercial serving training is permitted (D13).
    license: str = "unknown"
    commercial_ok: bool = False
    # Optional pinned HF git revision (commit SHA / tag) for reproducibility (Review 6 Low).
    revision: str | None = None


# Primary train/eval packs — Hugging Face only (no Google Drive).
# Note: Third-party unpinned mirrors (e.g. 34data/FantasyID-real) are intentionally excluded
# (Review 6 Low). Mount official Idiap Zenodo FantasyID open splits or CC0 commercial packs
# locally under HONMONO_DATA_ROOT.
HF_CORPORA: dict[str, HfCorpus] = {
    "doc_protocol": HfCorpus(
        name="doc_protocol",
        repo_id="Jason37437/Doc-Protocol-Data",
        local_subdir="doc_protocol",
        domain="general_doc",
        lane="digital",
        zip_file="cutted_datasets_fakes.zip",
        description="Cross-domain T-SROIE + OSTF + TPIC-13 + RTM (512² patches)",
        license="other (mixed academic non-commercial)",
        commercial_ok=False,
    ),
    "aiforge_doc": HfCorpus(
        name="aiforge_doc",
        repo_id="Scam-AI/AIForge-Doc-v1",
        local_subdir="aiforge_doc",
        domain="banking",
        lane="scan",
        description="Paired receipt/form forgeries with forgery masks (gated HF)",
        gated=True,
        license="CC BY-NC-SA 4.0",
        commercial_ok=False,
    ),
    "aiforge_doc_v2": HfCorpus(
        name="aiforge_doc_v2",
        repo_id="Scam-AI/AIForge-Doc-v2",
        local_subdir="aiforge_doc_v2",
        domain="banking",
        lane="scan",
        description="GPT-Image-2 forgeries, same layout as v1 (gated HF)",
        gated=True,
        license="CC BY-NC-SA 4.0",
        commercial_ok=False,
    ),
    "realtext_v2": HfCorpus(
        name="realtext_v2",
        repo_id="vankey/RealText-V2",
        local_subdir="realtext_v2",
        domain="general_doc",
        lane="digital",
        description="Multilingual doc forgery train split (~13.5k) with masks",
        license="CC BY-NC 4.0",
        commercial_ok=False,
    ),
    "tamperflow": HfCorpus(
        name="tamperflow",
        repo_id="kriyam-ai/kriyam-tamperflow",
        local_subdir="tamperflow",
        domain="banking",
        lane="scan",
        description="Indian ID/invoice/medical docs with compression tiers",
        license="CC BY-NC 4.0",
        commercial_ok=False,
    ),
}

# License table for all registered local/HF corpora (D13).
CORPUS_LICENSES: dict[str, tuple[str, bool]] = {
    "commercial_scan": ("proprietary/CC0", True),
    "commercial_photo": ("proprietary/CC0", True),
    "commercial_digital": ("proprietary/CC0", True),
    "fantasyid": (
        "Idiap FantasyID open split (official Zenodo record; local mount only, excludes restricted val)",
        True,
    ),
    "aiforge_doc": (HF_CORPORA["aiforge_doc"].license, HF_CORPORA["aiforge_doc"].commercial_ok),
    "aiforge_doc_v2": (
        HF_CORPORA["aiforge_doc_v2"].license,
        HF_CORPORA["aiforge_doc_v2"].commercial_ok,
    ),
    "realtext_v2": (HF_CORPORA["realtext_v2"].license, HF_CORPORA["realtext_v2"].commercial_ok),
    "tamperflow": (HF_CORPORA["tamperflow"].license, HF_CORPORA["tamperflow"].commercial_ok),
    "doc_protocol": (HF_CORPORA["doc_protocol"].license, HF_CORPORA["doc_protocol"].commercial_ok),
    "rtm": ("academic non-commercial (Doc-Protocol)", False),
    "t_sroie": ("academic non-commercial (Doc-Protocol)", False),
    "ostf": ("academic non-commercial (Doc-Protocol)", False),
    "tampered_ic13": ("academic non-commercial (Doc-Protocol)", False),
}


def corpus_commercial_ok(name: str) -> bool:
    entry = CORPUS_LICENSES.get(str(name).strip().lower())
    return bool(entry[1]) if entry is not None else False


def corpus_license(name: str) -> str:
    entry = CORPUS_LICENSES.get(str(name).strip().lower())
    return entry[0] if entry is not None else "unknown"


# Default HF packs pulled by `honmono dt datasets-pull` when commercial_only is disabled.
# Add `--include-large` to also pull RealText-V2 and TamperFlow.
DEFAULT_PULL: tuple[str, ...] = ("doc_protocol", "aiforge_doc", "aiforge_doc_v2")

# Map extracted Doc-Protocol folder name prefixes → our loader subdirs.
DOC_PROTOCOL_ALIASES: dict[str, str] = {
    "t-sroie": "t_sroie",
    "t_sroie": "t_sroie",
    "tsroie": "t_sroie",
    "ostf": "ostf",
    "tpic": "tampered_ic13",
    "tpic-13": "tampered_ic13",
    "tpic_13": "tampered_ic13",
    "tampered-ic13": "tampered_ic13",
    "tampered_ic13": "tampered_ic13",
    "rtm": "rtm",
    "realtextmanipulation": "rtm",
}
