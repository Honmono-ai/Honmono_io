"""Bridge global θ checkpoints into honmono-api serving manifests."""

from __future__ import annotations

import contextlib
import json
import logging
from pathlib import Path
from typing import Any

from honmono.core.lanes import Lane
from honmono.dt.constants import DT_HF_REPO
from honmono.dt.materialize import materialize_serving_package

log = logging.getLogger("honmono.dt.serving_bridge")


def should_serve_global() -> bool:
    """Always true — customers are served the shared global checkpoint."""
    return True


def build_global_serving_manifest(
    lane: Lane | str,
    global_dir: Path | str,
    *,
    round_index: int,
    digest: str,
    score: float = 1.0,
    hf_repo: str | None = None,
    hf_revision: str = "main",
    package_root: str | None = None,
) -> dict[str, Any]:
    """Shape compatible with honmono-api ``serving.lanes`` (mode=distributed)."""
    lane_obj = Lane.parse(lane)
    root = Path(global_dir)
    dig = (digest or "").lower()
    repo = (hf_repo if hf_repo is not None else DT_HF_REPO).strip()
    if repo:
        path_in_repo = f"dt/global/{lane_obj.value}/r{int(round_index)}"
        package_ref = f"hf://{repo}@{hf_revision}/{path_in_repo}"
    else:
        package_ref = f"global://{lane_obj.value}/{dig}" if dig else str(root)
    entry = {
        "lane": lane_obj.value,
        "package_ref": package_ref,
        "package_root": package_root if package_root is not None else str(root),
        "lane_digest": dig,
        "miner": "global",
        "rank": 1,
        "score": float(score),
        "mode": "distributed",
        "round": int(round_index),
    }
    return {
        "format": "honmono-serving/1",
        "mechanism": "1.5.0-dt",
        "serving": {"lanes": [entry]},
        "leaderboard": {
            "rows": [
                {
                    "rank": 1,
                    "miner": "global",
                    "lane": lane_obj.value,
                    "jobs": 0,
                    "score": float(score),
                    "package_ref": package_ref,
                    "hotkey": "global",
                    "mode": "distributed",
                }
            ]
        },
    }


def write_global_serving(
    out_path: Path | str,
    lane: Lane | str,
    global_dir: Path | str,
    *,
    round_index: int,
    digest: str,
    score: float = 1.0,
    hf_repo: str | None = None,
    hf_revision: str = "main",
    materialize_to: Path | str | None = None,
    smoke: bool = True,
) -> dict[str, Any]:
    """Write serving manifest; optionally materialize an Engine-ready package tree.

    When ``materialize_to`` is set and ``smoke`` is True, runs predict smoke before
    writing the manifest (Templar/gap serving cutover gate).
    """
    package_root = None
    smoke_report: dict[str, Any] | None = None
    if materialize_to is not None:
        package_root = str(
            materialize_serving_package(global_dir, materialize_to, lane=lane)
        )
        if smoke:
            from honmono.dt.materialize import smoke_serving_package

            smoke_report = smoke_serving_package(package_root)
    manifest = build_global_serving_manifest(
        lane,
        global_dir,
        round_index=round_index,
        digest=digest,
        score=score,
        hf_repo=hf_repo,
        hf_revision=hf_revision,
        package_root=package_root,
    )
    if smoke_report is not None:
        manifest["smoke"] = smoke_report
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def resolve_global_package(
    lane: Lane | str,
    *,
    cache_dir: Path | str,
    package_ref: str = "",
    package_root: str = "",
    round_index: int | None = None,
) -> Path:
    """Resolve ``hf://`` / ``global://`` / local path into an Engine package root.

    Downloads from HF when needed (requires ``HONMONO_DT_HF_REPO`` / token).
    """
    from honmono.dt.hf_store import HfDtStore, HfRef, HfStoreError
    from honmono.dt.store import FileStore

    lane_obj = Lane.parse(lane)
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    pkg_dest = cache / "serving_pkg"

    # Explicit local package root that already has lane folders.
    if package_root:
        root = Path(package_root)
        if (root / lane_obj.value / "model.safetensors").is_file() or (
            root / lane_obj.value / "model.py"
        ).is_file():
            return root

    ref = HfRef.parse(package_ref) if package_ref else None
    store_cache = FileStore(cache / "filestore")
    global_dir: Path | None = None

    if ref is not None:
        try:
            hf = HfDtStore(store_cache, repo=ref.repo)
            # path like dt/global/scan/r3
            parts = ref.path_in_repo.strip("/").split("/")
            round_from_path = None
            for part in parts:
                if part.startswith("r") and part[1:].isdigit():
                    round_from_path = int(part[1:])
            global_dir = hf.pull_global(lane_obj.value, round_from_path)
        except (HfStoreError, FileNotFoundError, ValueError) as exc:
            log.warning("HF resolve failed for %s: %s", package_ref, exc)

    if global_dir is None and package_ref.startswith("global://"):
        # global://scan/<digest> — look up digest in local cache latest
        with contextlib.suppress(FileNotFoundError):
            global_dir = store_cache.get_global(lane_obj.value, round_index)

    if global_dir is None and package_root:
        candidate = Path(package_root)
        if (candidate / "model.safetensors").is_file():
            global_dir = candidate

    if global_dir is None:
        raise FileNotFoundError(
            f"cannot resolve serving package for lane={lane_obj.value} ref={package_ref!r}"
        )

    return materialize_serving_package(global_dir, pkg_dest, lane=lane_obj)
