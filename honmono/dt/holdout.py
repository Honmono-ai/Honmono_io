"""Private rotating holdout for validators (miner-invisible).

Pool sources (first hit wins):
1. ``HONMONO_DT_HOLDOUT_ROOT`` — owner-distributed sealed tree
2. ``HONMONO_DATA_ROOT`` corpora with ``Split.HOLDOUT`` samples
3. Synthetic batches (CI / unset) when ``allow_synthetic``

Rotation: deterministic subset of the sealed pool per ``(secret, lane, round)``.
"""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from typing import Any

import torch

from honmono.core.lanes import Lane
from honmono.dt.constants import DT_HOLDOUT_N, DT_HOLDOUT_ROOT, DT_HOLDOUT_SECRET
from honmono.dt.data import batches_from_items, synthetic_task_batches
from honmono.starter.common import TrainItem

log = logging.getLogger("honmono.dt.holdout")


def _rotation_seed(
    lane: str, round_index: int, secret: str, *, validator_hotkey: str = "",
) -> int:
    """Derive per-validator private rotation seed (L4: no shared secret required across validators)."""
    material = f"{secret}|{validator_hotkey}|{lane}|{int(round_index)}".encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")


def _select_rotated(
    items: list[TrainItem],
    *,
    lane: str,
    round_index: int,
    secret: str,
    n: int,
    validator_hotkey: str = "",
) -> list[TrainItem]:
    if not items:
        return []
    seed = _rotation_seed(lane, round_index, secret, validator_hotkey=validator_hotkey)
    order = sorted(
        range(len(items)),
        key=lambda i: hashlib.sha256(f"{seed}:{i}:{items[i].path}".encode()).digest(),
    )
    take = max(1, min(int(n), len(items)))
    return [items[i] for i in order[:take]]


def _find_companion_mask(image_path: Path, search_root: Path) -> Path | None:
    """Locate an optional forged-region mask for ``image_path`` under guide layouts (F13)."""
    mask_exts = (".png", ".tif", ".tiff", ".bmp", ".jpg", ".jpeg")
    mask_dirs = (
        image_path.parent.parent / "masks",
        image_path.parent.parent / "mask",
        search_root / "masks",
        search_root / "mask",
    )
    stem = image_path.stem
    for mdir in mask_dirs:
        if not mdir.is_dir():
            continue
        for ext in mask_exts:
            cand = mdir / f"{stem}{ext}"
            if cand.is_file():
                return cand
    return None


def _items_from_holdout_root(root: Path, lane: Lane) -> list[TrainItem]:
    """Sealed tree: ``root/{lane}/authentic|forged[/masks]/…`` or flat ``root/authentic|forged``."""
    from honmono.dt.datasets.base import list_images
    from honmono.starter.common import TrainItem as TI
    from honmono.starter.common import items_from_sources

    lane_dir = root / lane.value
    search = lane_dir if lane_dir.is_dir() else root
    if not search.is_dir():
        return []
    # Prefer sources-style layout (real/fake) via starter helper.
    try:
        sourced = items_from_sources(search, lane)
        if sourced:
            return [
                TI(
                    it.path,
                    it.label,
                    mask=it.mask or (
                        _find_companion_mask(it.path, search) if it.label == 1 else None
                    ),
                )
                for it in sourced
            ]
    except Exception:  # noqa: BLE001
        pass
    out: list[TI] = []
    auth_names = {"authentic", "bonafide", "real", "genuine", "pristine"}
    fake_names = {"forged", "fake", "tampered", "attack", "fraud"}
    for folder in search.rglob("*"):
        if not folder.is_dir():
            continue
        name = folder.name.lower()
        if name in auth_names:
            out.extend(TI(p, 0) for p in list_images(folder))
        elif name in fake_names:
            out.extend(
                TI(p, 1, mask=_find_companion_mask(p, search))
                for p in list_images(folder)
            )
    return out


def _items_from_corpora(lane: Lane) -> list[TrainItem]:
    from honmono.dt.datasets import Split, load_mixed

    samples = load_mixed(lane=lane, split=Split.HOLDOUT)
    if not samples:
        # Prefer test over train so miners' train shards stay disjoint when possible.
        samples = load_mixed(lane=lane, split=Split.TEST)
    return [s.to_train_item() for s in samples]


def load_sealed_holdout_items(
    lane: Lane | str,
    *,
    round_index: int = 0,
    validator_hotkey: str = "",
    exclude_paths: set[Path] | None = None,
) -> list[TrainItem]:
    """Load validator-local sealed pool and rotate with this validator's private seed (L4/F13)."""
    lane_obj = Lane.parse(lane)
    secret = (
        os.environ.get("HONMONO_DT_HOLDOUT_SECRET")
        or DT_HOLDOUT_SECRET
        or os.environ.get("HONMONO_TESTSET_SEED", "")
        or ""
    ).strip()
    if not secret:
        allow_synth = (os.environ.get("HONMONO_DT_ALLOW_SYNTHETIC") or "0").strip().lower() in {
            "1", "true", "yes", "on",
        }
        if not allow_synth:
            raise FileNotFoundError(
                "HONMONO_DT_HOLDOUT_SECRET (local per-validator secret) is required unless "
                "HONMONO_DT_ALLOW_SYNTHETIC=1"
            )
        secret = "honmono-dev-insecure"
    n = max(1, DT_HOLDOUT_N)
    items: list[TrainItem] = []
    root_raw = (os.environ.get("HONMONO_DT_HOLDOUT_ROOT") or DT_HOLDOUT_ROOT).strip()
    candidates: list[Path] = []
    if root_raw:
        candidates.append(Path(root_raw).expanduser())
    try:
        from honmono.dt.datasets.registry import data_root

        dr = data_root()
        if dr is not None:
            candidates.append(dr / "holdout")
    except Exception:  # noqa: BLE001
        pass
    for candidate in candidates:
        items = _items_from_holdout_root(candidate, lane_obj)
        if items:
            break
    if not items:
        allow_synth = (os.environ.get("HONMONO_DT_ALLOW_SYNTHETIC") or "0").strip().lower() in {
            "1", "true", "yes", "on",
        }
        # Public TEST/HOLDOUT splits are trainable by miners (D6).
        items = [] if not allow_synth else _items_from_corpora(lane_obj)
    if not items:
        return []
    if exclude_paths:
        disjoint = [it for it in items if it.path not in exclude_paths]
        if disjoint:
            items = disjoint
    return _select_rotated(
        items,
        lane=lane_obj.value,
        round_index=round_index,
        secret=secret,
        n=n,
        validator_hotkey=validator_hotkey,
    )


def gate_batches_for_validator(
    lane: Lane | str,
    *,
    round_index: int = 0,
    validator_hotkey: str = "",
    **kwargs: Any,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Disjoint rotated subset for the merge gate whenever pool > DT_HOLDOUT_N (D6/L4/F13)."""
    exclude: set[Path] | None = None
    try:
        scoring_items = load_sealed_holdout_items(
            lane, round_index=round_index, validator_hotkey=validator_hotkey,
        )
        if scoring_items:
            exclude = {it.path for it in scoring_items}
    except Exception:  # noqa: BLE001
        exclude = None
    return holdout_batches_for_validator(
        lane,
        round_index=int(round_index) + 1_000_003,
        validator_hotkey=validator_hotkey,
        exclude_paths=exclude,
        **kwargs,
    )


def _items_by_dataset_from_holdout_root(root: Path, lane: Lane) -> dict[str, list[TrainItem]]:
    """Detect per-dataset holdout subfolders ``root/{lane}/{dataset}/authentic|forged``."""
    lane_dir = root / lane.value
    search = lane_dir if lane_dir.is_dir() else root
    if not search.is_dir():
        return {}
    reserved = {
        "authentic", "bonafide", "real", "genuine", "pristine",
        "forged", "fake", "tampered", "attack", "fraud",
        "masks", "mask",
    }
    slices: dict[str, list[TrainItem]] = {}
    for child in sorted(search.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        if child.name.lower() in reserved:
            continue
        sub_items = _items_from_holdout_root(child, lane)
        if sub_items:
            slices[child.name.lower()] = sub_items
    return slices


def load_sealed_holdout_slices(
    lane: Lane | str,
    *,
    round_index: int = 0,
    validator_hotkey: str = "",
    exclude_paths: set[Path] | None = None,
) -> dict[str, list[TrainItem]]:
    """Load stratified per-dataset sealed holdout slices (equal quota per dataset)."""
    lane_obj = Lane.parse(lane)
    secret = (
        os.environ.get("HONMONO_DT_HOLDOUT_SECRET")
        or DT_HOLDOUT_SECRET
        or os.environ.get("HONMONO_TESTSET_SEED", "")
        or ""
    ).strip()
    if not secret:
        allow_synth = (os.environ.get("HONMONO_DT_ALLOW_SYNTHETIC") or "0").strip().lower() in {
            "1", "true", "yes", "on",
        }
        if not allow_synth:
            raise FileNotFoundError(
                "HONMONO_DT_HOLDOUT_SECRET (local per-validator secret) is required unless "
                "HONMONO_DT_ALLOW_SYNTHETIC=1"
            )
        secret = "honmono-dev-insecure"

    root_raw = (os.environ.get("HONMONO_DT_HOLDOUT_ROOT") or DT_HOLDOUT_ROOT).strip()
    candidates: list[Path] = []
    if root_raw:
        candidates.append(Path(root_raw).expanduser())
    try:
        from honmono.dt.datasets.registry import data_root

        dr = data_root()
        if dr is not None:
            candidates.append(dr / "holdout")
    except Exception:  # noqa: BLE001
        pass

    raw_slices: dict[str, list[TrainItem]] = {}
    for candidate in candidates:
        raw_slices = _items_by_dataset_from_holdout_root(candidate, lane_obj)
        if len(raw_slices) >= 2:
            break
    if len(raw_slices) < 2:
        items = load_sealed_holdout_items(
            lane_obj,
            round_index=round_index,
            validator_hotkey=validator_hotkey,
            exclude_paths=exclude_paths,
        )
        return {"all": items} if items else {}

    per_slice = max(2, int(DT_HOLDOUT_N) // len(raw_slices))
    rotated: dict[str, list[TrainItem]] = {}
    for ds_name, items in sorted(raw_slices.items()):
        pool = items
        if exclude_paths:
            disjoint = [it for it in items if it.path not in exclude_paths]
            if disjoint:
                pool = disjoint
        rotated[ds_name] = _select_rotated(
            pool,
            lane=f"{lane_obj.value}:{ds_name}",
            round_index=round_index,
            secret=secret,
            n=per_slice,
            validator_hotkey=validator_hotkey,
        )
    return rotated


def holdout_slices_for_validator(
    lane: Lane | str,
    *,
    round_index: int = 0,
    batch_size: int = 4,
    size: int | None = None,
    n_batches_per_slice: int | None = None,
    allow_synthetic: bool = True,
    validator_hotkey: str = "",
    exclude_paths: set[Path] | None = None,
) -> dict[str, list[tuple]]:
    """Validator-only per-dataset holdout batches for strict all-dataset coverage checks."""
    from honmono.dt.constants import DT_HOLDOUT_SIZE

    lane_obj = Lane.parse(lane)
    eff_size = int(DT_HOLDOUT_SIZE if size is None else size)
    try:
        slices = load_sealed_holdout_slices(
            lane_obj,
            round_index=round_index,
            validator_hotkey=validator_hotkey,
            exclude_paths=exclude_paths,
        )
    except FileNotFoundError:
        if allow_synthetic:
            return {}
        raise
    if len(slices) < 2:
        return {}
    secret = (
        os.environ.get("HONMONO_DT_HOLDOUT_SECRET")
        or DT_HOLDOUT_SECRET
        or os.environ.get("HONMONO_TESTSET_SEED", "")
        or "honmono-dev-insecure"
    )
    out: dict[str, list[tuple]] = {}
    for ds_name, items in sorted(slices.items()):
        batches = batches_from_items(
            items,
            batch_size=batch_size,
            size=eff_size,
            include_masks=True,
            seed=_rotation_seed(
                f"{lane_obj.value}:{ds_name}",
                round_index,
                secret,
                validator_hotkey=validator_hotkey,
            ),
        )
        if batches:
            out[ds_name] = (
                batches if n_batches_per_slice is None else batches[: max(1, int(n_batches_per_slice))]
            )
    return out


def holdout_batches_for_validator(
    lane: Lane | str,
    *,
    round_index: int = 0,
    batch_size: int = 4,
    size: int | None = None,
    n_batches: int | None = None,
    allow_synthetic: bool = True,
    holdout_seed: int = 99,
    validator_hotkey: str = "",
    exclude_paths: set[Path] | None = None,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Validator-only batches rotated with this validator's private secret + hotkey (L4)."""
    from honmono.dt.constants import DT_HOLDOUT_SIZE

    lane_obj = Lane.parse(lane)
    size = int(DT_HOLDOUT_SIZE if size is None else size)
    items = load_sealed_holdout_items(
        lane_obj,
        round_index=round_index,
        validator_hotkey=validator_hotkey,
        exclude_paths=exclude_paths,
    )
    if items:
        secret = (
            os.environ.get("HONMONO_DT_HOLDOUT_SECRET")
            or DT_HOLDOUT_SECRET
            or os.environ.get("HONMONO_TESTSET_SEED", "")
            or "honmono-dev-insecure"
        )
        batches = batches_from_items(
            items,
            batch_size=batch_size,
            size=size,
            include_masks=True,
            seed=_rotation_seed(
                lane_obj.value,
                round_index,
                secret,
                validator_hotkey=validator_hotkey,
            ),
        )
        if batches:
            log.info(
                "holdout sealed lane=%s round=%s items=%s batches=%s",
                lane_obj.value,
                round_index,
                len(items),
                len(batches),
            )
            if n_batches is None:
                return batches
            return batches[: max(1, int(n_batches))]
    if not allow_synthetic:
        raise FileNotFoundError(
            "no sealed holdout; set HONMONO_DT_HOLDOUT_ROOT or corpora holdout/test splits "
            "(synthetic disabled — set HONMONO_DT_ALLOW_SYNTHETIC=1 only for CI)"
        )
    log.warning("holdout falling back to synthetic lane=%s (CI/demo only)", lane_obj.value)
    n_synth = 4 if n_batches is None else max(1, int(n_batches))
    return synthetic_task_batches(
        lane_obj,
        seed=holdout_seed + int(round_index) * 1_009,
        n=n_synth,
        batch=batch_size,
        size=min(size, 64),
        signal_strength=0.9,
    )
