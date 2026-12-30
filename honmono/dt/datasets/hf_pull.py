"""Download forgery corpora from Hugging Face into HONMONO_DATA_ROOT."""

from __future__ import annotations

import json
import logging
import os
import shutil
import zipfile
from pathlib import Path

from honmono.dt.datasets.base import env_root
from honmono.dt.datasets.hf_catalog import (
    DEFAULT_PULL,
    DOC_PROTOCOL_ALIASES,
    HF_CORPORA,
    HfCorpus,
)
from honmono.dt.datasets.registry import data_root

log = logging.getLogger("honmono.dt.datasets.hf_pull")

_COMPLETE_MARKER = ".honmono_complete.json"
_MARKER_SCHEMA_VERSION = 2
_DOC_PROTOCOL_PROMOTED = ("rtm", "t_sroie", "ostf", "tampered_ic13")


def _read_complete_marker(target: Path) -> dict[str, object] | None:
    marker = target / _COMPLETE_MARKER
    if not marker.is_file():
        return None
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:  # noqa: BLE001
        return None


def _write_complete_marker(corpus: HfCorpus, target: Path, *, smoke: bool) -> None:
    payload = {
        "corpus": corpus.name,
        "repo_id": corpus.repo_id,
        "revision": corpus.revision,
        "smoke": bool(smoke),
        "schema_version": _MARKER_SCHEMA_VERSION,
    }
    marker = target / _COMPLETE_MARKER
    tmp = target / f"{_COMPLETE_MARKER}.tmp"
    tmp.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(marker)


def _pull_is_complete(
    corpus: HfCorpus,
    target: Path,
    *,
    data_root_path: Path,
    smoke: bool,
) -> bool:
    """True only when a valid completion marker proves the requested pull finished."""
    if not target.is_dir() or not _snapshot_ready(corpus, target):
        return False
    marker = _read_complete_marker(target)
    if marker is None:
        return False
    if marker.get("corpus") != corpus.name or marker.get("repo_id") != corpus.repo_id:
        return False
    if int(marker.get("schema_version") or 0) < _MARKER_SCHEMA_VERSION:
        return False
    if not smoke and bool(marker.get("smoke", True)):
        # A previous --smoke pull must NEVER satisfy a full pull!
        return False
    if smoke and not _smoke_ready(corpus, target):
        return False
    if corpus.name == "doc_protocol":
        for sub in _DOC_PROTOCOL_PROMOTED:
            tr = data_root_path / sub / "train"
            if not tr.is_dir() or not any(tr.iterdir()):
                return False
    return True


def _token() -> str | None:
    return (
        os.environ.get("HONMONO_DT_HF_TOKEN")
        or os.environ.get("HF_TOKEN")
        or None
    )


def ensure_data_root(explicit: Path | None = None) -> Path:
    root = explicit or data_root() or env_root("HONMONO_DATA_ROOT")
    if root is None:
        root = Path(os.environ.get("HONMONO_DATA_ROOT") or "data/honmono-corpora")
    root = Path(root).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    os.environ["HONMONO_DATA_ROOT"] = str(root)
    return root


def pull_corpus(
    name: str,
    *,
    dest_root: Path | None = None,
    force: bool = False,
    smoke: bool = False,
    allow_noncommercial: bool = False,
) -> dict[str, object]:
    """Download one catalog entry. Returns a status dict.

    ``smoke=True`` pulls a smaller slice when the catalog supports it
    (e.g. AIForge TestingSet only) so miners can train without the full pack.
    """
    from honmono.dt.datasets.registry import commercial_only_enabled

    corpus = HF_CORPORA.get(name)
    if corpus is None:
        raise KeyError(f"unknown HF corpus {name!r}; known: {sorted(HF_CORPORA)}")
    if not corpus.commercial_ok and commercial_only_enabled() and not allow_noncommercial:
        raise PermissionError(
            f"{name} ({corpus.repo_id}) is licensed {corpus.license!r} (non-commercial). "
            "Set HONMONO_DT_COMMERCIAL_ONLY=0 or pass allow_noncommercial=True "
            "for research/testnet only (D13)."
        )
    root = ensure_data_root(dest_root)
    target = root / corpus.local_subdir
    if not force and _pull_is_complete(corpus, target, data_root_path=root, smoke=smoke):
        # Still normalize parquet / aliases if needed.
        _postprocess_snapshot(corpus, target)
        return {
            "name": name,
            "repo_id": corpus.repo_id,
            "status": "cached",
            "path": str(target),
        }

    from huggingface_hub import hf_hub_download, snapshot_download

    token = _token()
    free = shutil.disk_usage(root).free
    if free < 4 * 1024**3:
        raise RuntimeError(
            f"need at least 4 GiB free before pulling {name}; have {free / 1024**3:.1f} GiB"
        )
    if corpus.zip_file:
        dl_kwargs: dict[str, object] = {
            "repo_id": corpus.repo_id,
            "filename": corpus.zip_file,
            "repo_type": "dataset",
            "token": token,
        }
        if corpus.revision:
            dl_kwargs["revision"] = corpus.revision
        archive = hf_hub_download(**dl_kwargs)
        extract_dir = root / f".extract_{corpus.name}"
        if extract_dir.exists():
            shutil.rmtree(extract_dir)
        extract_dir.mkdir(parents=True)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(extract_dir)
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True)
        _promote_doc_protocol(extract_dir, root, target)
        shutil.rmtree(extract_dir, ignore_errors=True)
        _write_complete_marker(corpus, target, smoke=False)
    else:
        if target.exists() and force:
            shutil.rmtree(target)
        # Clear any stale marker before resuming/pulling, and remove smoke TrainingSet symlink
        # before a full AIForge pull so real TrainingSet files do not write into TestingSet.
        stale_marker = target / _COMPLETE_MARKER
        if stale_marker.exists():
            stale_marker.unlink(missing_ok=True)
        if not smoke and corpus.name.startswith("aiforge"):
            training_link = target / "TrainingSet"
            if training_link.is_symlink():
                training_link.unlink()
        patterns = _smoke_patterns(corpus) if smoke else None
        cache_dir = target / ".hf-cache"
        kwargs: dict[str, object] = {
            "repo_id": corpus.repo_id,
            "repo_type": "dataset",
            "local_dir": str(target),
            "cache_dir": str(cache_dir),
            "token": token,
        }
        if corpus.revision:
            kwargs["revision"] = corpus.revision
        if patterns is not None:
            kwargs["allow_patterns"] = patterns
        snapshot_download(**kwargs)
        shutil.rmtree(cache_dir, ignore_errors=True)
        _postprocess_snapshot(corpus, target)
        if not _snapshot_ready(corpus, target):
            raise RuntimeError(
                f"{name} downloaded but is not usable yet; "
                "FantasyID needs parquet materialization into train images"
            )
        _write_complete_marker(corpus, target, smoke=smoke)

    return {
        "name": name,
        "repo_id": corpus.repo_id,
        "status": "downloaded",
        "path": str(target),
        "description": corpus.description,
        "smoke": smoke,
    }


def pull_all(
    *,
    names: list[str] | None = None,
    dest_root: Path | None = None,
    force: bool = False,
    skip_large: bool = True,
    smoke: bool = False,
    allow_noncommercial: bool = False,
) -> list[dict[str, object]]:
    """Pull default HF packs. ``skip_large`` omits RealText-V2 / TamperFlow."""
    from honmono.dt.datasets.registry import commercial_only_enabled

    strict = commercial_only_enabled() and not allow_noncommercial
    default = list(DEFAULT_PULL)
    if not skip_large:
        default.extend(["realtext_v2", "tamperflow"])
    selected = names or default
    reports = []
    for name in selected:
        corpus = HF_CORPORA.get(name)
        if corpus is not None and strict and not corpus.commercial_ok:
            reports.append(
                {
                    "name": name,
                    "repo_id": corpus.repo_id,
                    "status": "skipped_noncommercial",
                    "license": corpus.license,
                    "error": (
                        f"non-commercial license ({corpus.license}) blocked under "
                        "commercial-only mode (D13); "
                        "pass --allow-noncommercial for research/testnet only"
                    ),
                }
            )
            continue
        if corpus is not None and corpus.gated and not _token():
            reports.append(
                {
                    "name": name,
                    "repo_id": corpus.repo_id,
                    "status": "skipped_gated",
                    "error": (
                        "gated HF dataset — set HF_TOKEN / HONMONO_DT_HF_TOKEN "
                        "and accept the license on the Hub page"
                    ),
                }
            )
            continue
        try:
            reports.append(
                pull_corpus(
                    name,
                    dest_root=dest_root,
                    force=force,
                    smoke=smoke,
                    allow_noncommercial=allow_noncommercial,
                )
            )
        except Exception as exc:  # noqa: BLE001
            log.exception("pull failed for %s", name)
            reports.append({"name": name, "status": "error", "error": str(exc)})
    return reports


def _snapshot_ready(corpus: HfCorpus, target: Path) -> bool:
    """True only when a prior pull left usable files, not a partial cache."""
    if corpus.name == "fantasyid":
        if (target / "data.parquet").is_file():
            return True
        train = target / "train"
        return train.is_dir() and (
            any(train.rglob("*.jpg")) or any(train.rglob("*.png"))
        )
    ignore = {".cache", ".gitattributes", ".gitignore", "README.md", _COMPLETE_MARKER}
    return any(child.name not in ignore for child in target.iterdir())


def _smoke_patterns(corpus: HfCorpus) -> list[str] | None:
    """Smaller HF slices for CI / first-time miners (still real data)."""
    if corpus.name.startswith("aiforge"):
        return [
            "TestingSet/**",
            "README.md",
            "LICENSE",
            ".gitattributes",
        ]
    if corpus.name == "realtext_v2":
        # part000 is forged pages and masks. part002 holds pristine pages.
        # Reports and the other shards stay on the Hub.
        return [
            "train/image/part000/**",
            "train/mask/part000/**",
            "train/image/part002/*.png",
            "metadata.parquet",
            "README.md",
            ".gitattributes",
        ]
    return None


def _smoke_ready(corpus: HfCorpus, target: Path) -> bool:
    """True when a smoke pull already has the files that slice needs."""
    if corpus.name != "realtext_v2":
        return _snapshot_ready(corpus, target)
    forged = target / "train" / "image" / "part000"
    masks = target / "train" / "mask" / "part000"
    authentic = target / "train" / "image" / "part002"
    return (
        forged.is_dir()
        and masks.is_dir()
        and authentic.is_dir()
        and any(forged.glob("*.jpg"))
        and any(masks.glob("*_mask.png"))
        and any(authentic.glob("*.png"))
    )


def _promote_doc_protocol(extract_dir: Path, data_root_path: Path, bundle_target: Path) -> None:
    """Map zip contents into both ``doc_protocol/`` and per-loader ``train/`` & ``test/`` dirs.

    Preserves BOTH ``*_train`` and ``*_test`` splits cleanly (never overwriting one with the other).
    """
    # Keep a copy of the raw extract tree under doc_protocol/
    for child in extract_dir.iterdir():
        dest = bundle_target / child.name
        if child.is_dir():
            shutil.copytree(child, dest, dirs_exist_ok=True)
        else:
            shutil.copy2(child, dest)

    # Promote recognized dataset folders into <data_root>/<alias>/<train|test>/
    candidates = sorted(p for p in bundle_target.rglob("*") if p.is_dir())
    for folder in candidates:
        raw_name = folder.name.lower().replace(" ", "")
        # Skip inner asset directories like images/ or masks/
        if raw_name in {"images", "masks", "mask", "jpegimages", "segmentationclass", "path_pkl"}:
            continue
        split_sub = ""
        cleaned = raw_name
        for suf, split_name in (
            ("_train", "train"),
            ("-train", "train"),
            ("_test", "test"),
            ("-test", "test"),
        ):
            if cleaned.endswith(suf):
                split_sub = split_name
                cleaned = cleaned[: -len(suf)]
                break
        alias = None
        for prefix, mapped in DOC_PROTOCOL_ALIASES.items():
            if cleaned == prefix or cleaned.startswith(prefix) or prefix in cleaned:
                alias = mapped
                break
        if alias is None:
            continue
        dest = data_root_path / alias / split_sub if split_sub else data_root_path / alias
        if dest.exists():
            shutil.rmtree(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(folder, dest)


def _postprocess_snapshot(corpus: HfCorpus, target: Path) -> None:
    """Normalize common HF layouts into our loader expectations."""
    if corpus.name.startswith("aiforge"):
        # Smoke pulls may only have TestingSet — mirror it for TRAIN loaders.
        testing = target / "TestingSet"
        training = target / "TrainingSet"
        if testing.is_dir() and not training.is_dir():
            training.symlink_to(testing, target_is_directory=True)
    if corpus.name == "fantasyid":
        _materialize_fantasyid(target)


def _materialize_fantasyid(target: Path) -> None:
    """FantasyID-real ships as ``data.parquet`` (image bytes + filename)."""
    train = target / "train"
    if train.is_dir() and any(train.rglob("*.jpg")):
        return
    images = list(target.rglob("*.jpg")) + list(target.rglob("*.png"))
    if images:
        bonafide = target / "train" / "bonafide"
        bonafide.mkdir(parents=True, exist_ok=True)
        for img in images:
            dest = bonafide / img.name
            if not dest.exists():
                shutil.copy2(img, dest)
        return

    parquet = target / "data.parquet"
    if not parquet.is_file():
        return
    try:
        import pyarrow.parquet as pq
    except Exception as exc:  # noqa: BLE001
        log.warning("cannot materialize FantasyID parquet → images: %s", exc)
        return

    bonafide = target / "train" / "bonafide"
    bonafide.mkdir(parents=True, exist_ok=True)
    parquet_file = pq.ParquetFile(parquet)
    written = 0
    for group in range(parquet_file.num_row_groups):
        table = parquet_file.read_row_group(group)
        names = table.column("filename").to_pylist() if "filename" in table.column_names else []
        blobs = table.column("image").to_pylist()
        for idx, blob in enumerate(blobs):
            name = str(names[idx] if idx < len(names) and names[idx] else f"{written:04d}.jpg")
            dest = bonafide / Path(name).name
            if dest.exists():
                written += 1
                continue
            payload = blob
            if isinstance(payload, dict):
                payload = payload.get("bytes")
            if not isinstance(payload, (bytes, bytearray)):
                continue
            dest.write_bytes(payload)
            written += 1
    log.info("materialized %s FantasyID images under %s", written, bonafide)
