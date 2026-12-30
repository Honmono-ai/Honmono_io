"""UID-seeded data assignment and page/batch loading for distributed training."""

from __future__ import annotations

import hashlib
import os
import random
from collections.abc import Sequence

import torch

from honmono.core.lanes import Lane
from honmono.starter.common import TrainItem


class MissingLaneDatasetsError(FileNotFoundError):
    """Raised when a lane is missing datasets or has undersized/truncated datasets."""

    def __init__(
        self,
        lane: str,
        missing: Sequence[str],
        *,
        undersized: dict[str, tuple[int, int]] | None = None,
    ) -> None:
        self.lane = str(lane)
        self.missing = tuple(missing)
        self.undersized: dict[str, tuple[int, int]] = dict(undersized or {})
        parts: list[str] = []
        if self.missing:
            parts.append(f"missing={', '.join(self.missing)}")
        if self.undersized:
            detail = ", ".join(
                f"{name} ({got}<{req})" for name, (got, req) in sorted(self.undersized.items())
            )
            parts.append(f"undersized={detail}")
        super().__init__(
            f"incomplete datasets for lane={self.lane}: {'; '.join(parts)}. "
            "Mount the FULL datasets (do not use --smoke): run "
            "`honmono dt datasets-pull --include-large` and "
            "`python scripts/generate_commercial_corpora.py --root \"$HONMONO_DATA_ROOT\"`."
        )


def _require_all_lane_datasets_default() -> bool:
    from honmono.dt.constants import DT_REQUIRE_ALL_LANE_DATASETS

    raw = os.environ.get("HONMONO_DT_REQUIRE_ALL_LANE_DATASETS")
    if raw is None or not raw.strip():
        raw = DT_REQUIRE_ALL_LANE_DATASETS
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def _shard_samples(
    samples: Sequence,
    *,
    shard: int,
    n_shards: int = 16,
) -> list[TrainItem]:
    owned: list[TrainItem] = []
    for sample in samples:
        digest = hashlib.sha256(f"{sample.dataset}:{sample.sample_id}".encode()).digest()
        if int.from_bytes(digest[:8], "big") % int(n_shards) == int(shard):
            owned.append(sample.to_train_item())
    if not owned and samples:
        ordered = [s.to_train_item() for s in samples]
        owned = ordered[int(shard) :: int(n_shards)] or ordered
    return owned


def _interleave_balanced(
    groups: dict[str, list[TrainItem]],
    *,
    seed: int = 0,
) -> list[TrainItem]:
    """Interleave items across all datasets AND balance classes 50/50 (authentic/forged).

    Several forged-only corpora (Doc-Protocol, AIForge-v2) have label=1 only; strict
    50/50 authentic/forged alternation across multi-dataset streams prevents models
    from developing a forged-class bias while still giving every dataset equal steps.
    """
    non_empty = {k: list(v) for k, v in sorted(groups.items()) if v}
    if not non_empty:
        return []
    rng = random.Random(int(seed))
    auth_by_ds: dict[str, list[TrainItem]] = {}
    forged_by_ds: dict[str, list[TrainItem]] = {}
    for key, items in non_empty.items():
        auth = [it for it in items if int(it.label) == 0]
        forged = [it for it in items if int(it.label) != 0]
        if auth:
            rng.shuffle(auth)
            auth_by_ds[key] = auth
        if forged:
            rng.shuffle(forged)
            forged_by_ds[key] = forged

    def _round_robin(by_ds: dict[str, list[TrainItem]]) -> list[TrainItem]:
        if not by_ds:
            return []
        keys = sorted(by_ds.keys())
        lengths = sorted(len(v) for v in by_ds.values())
        median_len = lengths[len(lengths) // 2]
        max_len = lengths[-1]
        target = max(1, min(max_len, max(32, median_len * 2)))
        stream: list[TrainItem] = []
        for idx in range(target):
            for key in keys:
                arr = by_ds[key]
                stream.append(arr[idx % len(arr)])
        return stream

    auth_stream = _round_robin(auth_by_ds)
    forged_stream = _round_robin(forged_by_ds)
    if not auth_stream:
        return forged_stream
    if not forged_stream:
        return auth_stream

    # Strictly alternate authentic (0) and forged (1) so every batch is 50/50 balanced.
    n_pairs = max(len(auth_stream), len(forged_stream))
    out: list[TrainItem] = []
    for idx in range(n_pairs):
        out.append(auth_stream[idx % len(auth_stream)])
        out.append(forged_stream[idx % len(forged_stream)])
    return out


def real_items_and_meta_for_lane(
    lane: Lane,
    *,
    uid: int,
    round_index: int,
    split: str = "train",
    require_all: bool | None = None,
    check_sizes: bool = True,
) -> tuple[dict[str, list[TrainItem]], dict[str, int], dict[str, str]]:
    """Load sharded real items grouped by dataset plus full corpus counts & fingerprints.

    When ``require_all`` is True, raises ``MissingLaneDatasetsError`` if ANY
    required dataset for ``lane`` is missing or (when ``check_sizes`` is True)
    has fewer samples than ``min_samples_for_dataset(name)``.
    """
    from honmono.dt.datasets import (
        LANE_CORPORA,
        Split,
        dataset_fingerprint,
        load_corpus,
        min_samples_for_dataset,
        prefer_real_data,
        required_datasets_for_lane,
    )
    from honmono.dt.datasets.hf_catalog import corpus_commercial_ok
    from honmono.dt.datasets.registry import commercial_only_enabled

    lane_obj = Lane.parse(lane)
    try:
        split_enum = Split(split)
    except ValueError:
        split_enum = Split.TRAIN

    strict_comm = commercial_only_enabled()
    lane_names = list(LANE_CORPORA.get(lane_obj, ()))
    if strict_comm:
        lane_names = [n for n in lane_names if corpus_commercial_ok(n)]
    required = list(required_datasets_for_lane(lane_obj, commercial_only=strict_comm))

    shard = assign_shard(uid, round_index)
    groups: dict[str, list[TrainItem]] = {}
    counts: dict[str, int] = {}
    fingerprints: dict[str, str] = {}
    for name in lane_names:
        samples = load_corpus(name, split_enum)
        if not samples:
            continue
        counts[name] = len(samples)
        fingerprints[name] = dataset_fingerprint(samples)
        sharded = _shard_samples(samples, shard=shard, n_shards=16)
        if sharded:
            groups[name] = sharded

    enforce_all = _require_all_lane_datasets_default() if require_all is None else bool(require_all)
    if enforce_all:
        missing = [name for name in required if name not in groups]
        undersized: dict[str, tuple[int, int]] = {}
        if check_sizes:
            for name in required:
                if name in counts:
                    min_req = min_samples_for_dataset(name)
                    if counts[name] < min_req:
                        undersized[name] = (counts[name], min_req)
        if missing or undersized:
            raise MissingLaneDatasetsError(lane_obj.value, missing, undersized=undersized)

    if not groups and prefer_real_data():
        raise FileNotFoundError(
            "HONMONO_DT_REQUIRE_REAL_DATA set (or corpora mounted) but no samples "
            f"for lane={lane_obj.value}. Set HONMONO_DATA_ROOT or "
            "HONMONO_DS_* paths."
        )
    return groups, counts, fingerprints


def real_items_by_dataset_for_lane(
    lane: Lane,
    *,
    uid: int,
    round_index: int,
    split: str = "train",
    require_all: bool | None = None,
) -> dict[str, list[TrainItem]]:
    """Load sharded real items grouped by dataset for ``lane``."""
    groups, _counts, _fps = real_items_and_meta_for_lane(
        lane,
        uid=uid,
        round_index=round_index,
        split=split,
        require_all=require_all,
    )
    return groups


def real_items_for_lane(
    lane: Lane,
    *,
    uid: int,
    round_index: int,
    split: str = "train",
    require_all: bool = False,
) -> list[TrainItem]:
    """Load balanced mixed real corpora for ``lane``, then take this miner's shard."""
    groups = real_items_by_dataset_for_lane(
        lane,
        uid=uid,
        round_index=round_index,
        split=split,
        require_all=require_all,
    )
    if not groups:
        return []
    return _interleave_balanced(groups, seed=int(uid) + int(round_index) * 31)


def training_batches_for_miner_with_meta(
    lane: Lane,
    *,
    uid: int,
    round_index: int,
    batch_size: int = 4,
    size: int = 512,
    allow_synthetic: bool = True,
    include_masks: bool = True,
    window_index: int = 0,
    require_all: bool | None = None,
    max_items: int | None = None,
    item_offset: int = 0,
) -> tuple[list[tuple], tuple[str, ...], dict[str, int], dict[str, str]]:
    """Return ``(batches, datasets_used, dataset_counts, dataset_fingerprints)``.

    When ``max_items`` is set, rotates by ``item_offset`` through the balanced
    interleaved per-dataset list and decodes ONLY ``max_items`` images per tick
    so multi-dataset lanes stay fast and OOM-free while sweeping every dataset
    equally across put ticks.
    """
    from honmono.dt.datasets import prefer_real_data

    enforce_all = (
        (not allow_synthetic) and _require_all_lane_datasets_default()
        if require_all is None
        else bool(require_all)
    )
    groups, counts, fingerprints = real_items_and_meta_for_lane(
        lane,
        uid=uid,
        round_index=round_index,
        require_all=enforce_all,
    )
    if groups:
        seed = int(uid) + int(round_index) * 17 + int(window_index) * 1_009
        items = _interleave_balanced(groups, seed=seed)
        if max_items is not None and int(max_items) > 0 and len(items) > int(max_items):
            n_total = len(items)
            take = max(len(groups), int(max_items))
            start = int(item_offset) % n_total
            items = [items[(start + i) % n_total] for i in range(min(take, n_total))]
        batches = batches_from_items(
            items,
            batch_size=batch_size,
            size=size,
            seed=seed,
            include_masks=include_masks,
            shuffle=False,
            authentic_crop_frac=0.25,
        )
        if batches:
            return batches, tuple(sorted(groups.keys())), counts, fingerprints
    if prefer_real_data() or not allow_synthetic:
        raise FileNotFoundError("no real training batches available")
    return (
        synthetic_task_batches(
            lane,
            n=4,
            batch=batch_size,
            size=min(size, 64),
            seed=int(uid) + int(round_index) + int(window_index) * 31,
        ),
        (),
        {},
        {},
    )


def training_batches_for_miner(
    lane: Lane,
    *,
    uid: int,
    round_index: int,
    batch_size: int = 4,
    size: int = 512,
    allow_synthetic: bool = True,
    include_masks: bool = True,
    window_index: int = 0,
    require_all: bool | None = None,
) -> list[tuple]:
    """Prefer real mixed corpora; optional synthetic fallback for CI."""
    batches, _datasets, _counts, _fps = training_batches_for_miner_with_meta(
        lane,
        uid=uid,
        round_index=round_index,
        batch_size=batch_size,
        size=size,
        allow_synthetic=allow_synthetic,
        include_masks=include_masks,
        window_index=window_index,
        require_all=require_all,
    )
    return batches


def assign_shard(uid: int, round_index: int, n_shards: int = 16) -> int:
    """Deterministic UID+round → shard id in ``[0, n_shards)``."""
    if n_shards < 1:
        raise ValueError("n_shards must be >= 1")
    digest = hashlib.sha256(f"{int(uid)}:{int(round_index)}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % int(n_shards)


def poc_shards(
    uid: int,
    round_index: int,
    n_shards: int = 16,
    *,
    secret: str = "",
) -> tuple[int, int]:
    """Return ``(assigned_shard, random_shard)`` with random ≠ assigned.

    When ``secret`` is set (validator holdout secret), miners cannot predict
    the random shard in advance (D8).
    """
    if n_shards < 2:
        raise ValueError("poc_shards requires n_shards >= 2")
    assigned = assign_shard(uid, round_index, n_shards)
    material = f"poc:{int(uid)}:{int(round_index)}:{secret}".encode()
    digest = hashlib.sha256(material).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    others = [i for i in range(int(n_shards)) if i != assigned]
    return assigned, rng.choice(others)


def items_for_shard(
    lane: Lane,
    *,
    shard: int,
    round_index: int = 0,
    n_shards: int = 16,
    split: str = "train",
) -> list[TrainItem]:
    """All real corpus items belonging to ``shard`` (for PoC assigned vs random)."""
    from honmono.dt.datasets import Split, load_mixed

    try:
        split_enum = Split(split)
    except ValueError:
        split_enum = Split.TRAIN
    samples = load_mixed(lane=Lane.parse(lane), split=split_enum)
    if not samples:
        return []
    owned: list[TrainItem] = []
    for sample in samples:
        digest = hashlib.sha256(f"{sample.dataset}:{sample.sample_id}".encode()).digest()
        if int.from_bytes(digest[:8], "big") % int(n_shards) == int(shard):
            owned.append(sample.to_train_item())
    if not owned:
        ordered = [s.to_train_item() for s in samples]
        owned = ordered[int(shard) :: int(n_shards)] or ordered
    return owned


def poc_batches_by_dataset_for_uid(
    lane: Lane,
    *,
    uid: int,
    round_index: int,
    batch_size: int = 4,
    size: int | None = None,
    n_batches_per_dataset: int | None = None,
    corpus_cache: dict[str, list] | None = None,
    shard_batch_cache: dict[tuple, list] | None = None,
) -> dict[str, tuple[list[tuple[torch.Tensor, torch.Tensor]], list[tuple[torch.Tensor, torch.Tensor]]]]:
    """Return ``{dataset: (assigned_batches, random_batches)}`` per mounted lane dataset.

    Prevents a single huge corpus from dominating PoC and hiding skipped datasets.
    Optional ``corpus_cache`` and ``shard_batch_cache`` let a validator reuse both
    corpus metadata and decoded shard tensors across all miners in a window
    (at most 16 shards exist regardless of whether 10 or 1,000 miners submit).
    """
    from honmono.dt.constants import DT_HOLDOUT_SECRET, DT_POC_BATCHES, DT_POC_SIZE
    from honmono.dt.datasets import LANE_CORPORA, Split, load_corpus
    from honmono.dt.datasets.hf_catalog import corpus_commercial_ok
    from honmono.dt.datasets.registry import commercial_only_enabled

    lane_obj = Lane.parse(lane)
    eff_size = int(DT_POC_SIZE if size is None else size)
    eff_batches = max(1, int(max(1, DT_POC_BATCHES // 2) if n_batches_per_dataset is None else n_batches_per_dataset))
    assigned_id, random_id = poc_shards(uid, round_index, secret=DT_HOLDOUT_SECRET)

    strict_comm = commercial_only_enabled()
    names = list(LANE_CORPORA.get(lane_obj, ()))
    if strict_comm:
        names = [n for n in names if corpus_commercial_ok(n)]

    def _get_shard_batches(name: str, samples: list, shard_id: int) -> list:
        key = (name, int(shard_id), int(round_index), int(batch_size), int(eff_size), int(eff_batches))
        if shard_batch_cache is not None and key in shard_batch_cache:
            return shard_batch_cache[key]
        items = _shard_samples(samples, shard=shard_id, n_shards=16)
        batches = batches_from_items(
            items,
            batch_size=batch_size,
            size=eff_size,
            seed=int(shard_id) * 10_007 + int(round_index),
            max_batches=eff_batches,
        )[:eff_batches]
        if shard_batch_cache is not None:
            shard_batch_cache[key] = batches
        return batches

    out: dict[str, tuple[list[tuple[torch.Tensor, torch.Tensor]], list[tuple[torch.Tensor, torch.Tensor]]]] = {}
    for name in names:
        if corpus_cache is not None:
            if name not in corpus_cache:
                corpus_cache[name] = load_corpus(name, Split.TRAIN)
            samples = corpus_cache[name]
        else:
            samples = load_corpus(name, Split.TRAIN)
        if not samples:
            continue
        a_batches = _get_shard_batches(name, samples, assigned_id)
        r_batches = _get_shard_batches(name, samples, random_id)
        if a_batches and r_batches:
            out[name] = (a_batches, r_batches)
    return out


def poc_batches_for_uid(
    lane: Lane,
    *,
    uid: int,
    round_index: int,
    batch_size: int = 4,
    size: int | None = None,
    n_batches: int | None = None,
    allow_synthetic: bool = False,
    shard_batch_cache: dict[tuple, list] | None = None,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], list[tuple[torch.Tensor, torch.Tensor]], str]:
    """Return ``(assigned_batches, random_batches, source)`` for Templar-style PoC (V7)."""
    from honmono.dt.constants import DT_HOLDOUT_SECRET, DT_POC_BATCHES, DT_POC_SIZE

    eff_size = int(DT_POC_SIZE if size is None else size)
    eff_batches = max(1, int(DT_POC_BATCHES if n_batches is None else n_batches))
    assigned_id, random_id = poc_shards(uid, round_index, secret=DT_HOLDOUT_SECRET)

    def _get_mixed_shard(shard_id: int) -> list:
        key = ("__mixed__", Lane.parse(lane).value, int(shard_id), int(round_index), int(batch_size), int(eff_size), int(eff_batches))
        if shard_batch_cache is not None and key in shard_batch_cache:
            return shard_batch_cache[key]
        shard_items = items_for_shard(lane, shard=shard_id, round_index=round_index)
        batches = batches_from_items(
            shard_items,
            batch_size=batch_size,
            size=eff_size,
            seed=int(shard_id) * 10_007 + int(round_index),
            max_batches=eff_batches,
        )[:eff_batches]
        if shard_batch_cache is not None:
            shard_batch_cache[key] = batches
        return batches

    assigned = _get_mixed_shard(assigned_id)
    random_b = _get_mixed_shard(random_id)
    if assigned and random_b:
        return assigned, random_b, "real"
    if not allow_synthetic:
        raise FileNotFoundError("no real PoC shards; mount corpora or allow synthetic")
    synth_size = min(eff_size, 64)
    assigned = synthetic_task_batches(
        lane,
        seed=assigned_id * 10_007 + 3,
        n=eff_batches,
        batch=batch_size,
        size=synth_size,
        signal_strength=0.9,
    )
    random_b = synthetic_task_batches(
        lane,
        seed=random_id * 10_007 + 3,
        n=eff_batches,
        batch=batch_size,
        size=synth_size,
        signal_strength=0.9,
    )
    return assigned, random_b, "synthetic"


def synthetic_task_batches(
    lane: Lane,
    *,
    n: int = 4,
    batch: int = 2,
    size: int = 64,
    seed: int = 0,
    signal_strength: float = 0.35,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Synthetic pages with a learnable label signal (not pure noise).

    Labels correlate with a planted corner pattern so honest SGD improves
    holdout BCE / MCC — required for golden improve tests.
    """
    del lane  # architecture-agnostic tensors
    strength = float(max(0.0, min(1.0, signal_strength)))
    g = torch.Generator().manual_seed(int(seed))
    patch = max(4, min(16, size // 4))
    out: list[tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(int(n)):
        labels = torch.randint(0, 2, (batch,), generator=g).float()
        pixels = torch.randint(
            0, 256, (batch, 3, size, size), generator=g, dtype=torch.uint8,
        ).float()
        boost = strength * 180.0
        for i in range(batch):
            region = pixels[i, :, :patch, :patch]
            if float(labels[i]) >= 0.5:
                pixels[i, :, :patch, :patch] = (region + boost).clamp(0, 255)
            else:
                pixels[i, :, :patch, :patch] = (region - boost).clamp(0, 255)
        out.append((pixels.to(torch.uint8), labels))
    return out


def _load_mask_tensor(item: TrainItem, size: int) -> torch.Tensor | None:
    """Load a pixel mask as float ``(size, size)`` in ``{0, 1}``. ``None`` if missing."""
    if item.mask is None:
        return None
    try:
        import numpy as np
        from PIL import Image

        with Image.open(item.mask) as opened:
            opened.load()
            image = opened.convert("L").resize((size, size), Image.Resampling.NEAREST)
        arr = torch.from_numpy(np.asarray(image, dtype=np.uint8).copy()).float() / 255.0
        return (arr >= 0.5).float()
    except Exception:  # noqa: BLE001
        return None


def _native_crop(image, size: int, rng: random.Random):
    """Extract a native ``size x size`` crop biased toward textured/text-rich regions."""
    from PIL import ImageStat

    max_x = image.width - size
    max_y = image.height - size
    if max_x <= 0 and max_y <= 0:
        return image.crop((0, 0, size, size))
    best_crop = None
    best_score = -1.0
    for _ in range(3):
        x0 = rng.randint(0, max_x) if max_x > 0 else 0
        y0 = rng.randint(0, max_y) if max_y > 0 else 0
        cand = image.crop((x0, y0, x0 + size, y0 + size))
        std = ImageStat.Stat(cand).stddev
        score = sum(std) / max(1, len(std))
        if score > best_score:
            best_score = score
            best_crop = cand
    return best_crop if best_crop is not None else image.crop((0, 0, size, size))


def _load_item_tensor(
    item: TrainItem,
    size: int,
    *,
    crop_rng: random.Random | None = None,
) -> torch.Tensor | None:
    """Load one TrainItem image as uint8 CHW ``(3, size, size)``.

    When ``crop_rng`` is supplied and the source image is at least ``size x size``,
    extracts a native ``size x size`` crop instead of downscaling the full page
    (supplies genuine 512x512 crops alongside forged Doc-Protocol crops so models
    do not learn a shortcut that every crop is forged).
    """
    try:
        from PIL import Image
    except ImportError:
        return None
    try:
        path = item.path
        if path.suffix.lower() == ".pdf":
            try:
                from honmono.media.page import rasterize_pdf

                image = rasterize_pdf(path.read_bytes())
            except Exception:  # noqa: BLE001 - graceful skip
                return None
        else:
            with Image.open(path) as opened:
                opened.load()
                image = opened.convert("RGB")
        if crop_rng is not None and image.width >= size and image.height >= size:
            image = _native_crop(image, size, crop_rng)
        else:
            image = image.resize((size, size), Image.Resampling.BILINEAR)
        import numpy as np

        arr = torch.from_numpy(np.asarray(image, dtype=np.uint8).copy())
        # HWC → CHW
        return arr.permute(2, 0, 1).contiguous()
    except Exception:  # noqa: BLE001 - torch/PIL vision load failed
        return None


def batches_from_items(
    items: Sequence[TrainItem],
    *,
    batch_size: int,
    size: int = 64,
    seed: int = 0,
    include_masks: bool = False,
    shuffle: bool = True,
    max_batches: int | None = None,
    authentic_crop_frac: float = 0.0,
) -> list[tuple]:
    """Load images via PIL/torch into ``(pixels uint8 NCHW, labels float)`` batches.

    When ``include_masks`` is set, each batch is
    ``(pixels, labels, masks NxHxW, has_mask N)`` so D15 can score location.
    When ``max_batches`` is set, stops decoding images as soon as
    ``max_batches * batch_size`` valid pages have been loaded.
    When ``authentic_crop_frac > 0``, deterministically loads that fraction of
    authentic (``label == 0``) high-res pages as native ``size x size`` crops
    so training batches include genuine crops alongside forged 512x512 crops.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    ordered = list(items)
    if shuffle:
        rng = random.Random(int(seed))
        rng.shuffle(ordered)

    max_items = (
        int(max_batches) * int(batch_size)
        if (max_batches is not None and int(max_batches) > 0)
        else None
    )
    crop_frac = max(0.0, min(1.0, float(authentic_crop_frac)))
    crop_rng = random.Random(int(seed) ^ 0x5A17C0DE) if crop_frac > 0.0 else None

    tensors: list[torch.Tensor] = []
    labels: list[float] = []
    masks: list[torch.Tensor] = []
    has_mask: list[float] = []
    for item in ordered:
        if max_items is not None and len(tensors) >= max_items:
            break
        use_crop_rng = None
        if crop_rng is not None and int(item.label) == 0:
            if crop_rng.random() < crop_frac:
                use_crop_rng = crop_rng
        tensor = _load_item_tensor(item, size, crop_rng=use_crop_rng)
        if tensor is None:
            continue
        tensors.append(tensor)
        labels.append(float(item.label))
        if include_masks:
            mask = _load_mask_tensor(item, size)
            if mask is None:
                masks.append(torch.zeros(size, size))
                has_mask.append(0.0)
            else:
                masks.append(mask)
                has_mask.append(1.0)

    if not tensors:
        return []

    out: list[tuple] = []
    for start in range(0, len(tensors), int(batch_size)):
        chunk_t = tensors[start : start + batch_size]
        chunk_y = labels[start : start + batch_size]
        pixels = torch.stack(chunk_t, dim=0)
        labs = torch.tensor(chunk_y, dtype=torch.float32)
        if include_masks:
            chunk_m = masks[start : start + batch_size]
            chunk_h = has_mask[start : start + batch_size]
            out.append((
                pixels,
                labs,
                torch.stack(chunk_m, dim=0),
                torch.tensor(chunk_h, dtype=torch.float32),
            ))
        else:
            out.append((pixels, labs))
    return out


def split_train_holdout(
    batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    holdout_frac: float,
    seed: int = 0,
) -> tuple[
    list[tuple[torch.Tensor, torch.Tensor]],
    list[tuple[torch.Tensor, torch.Tensor]],
]:
    """Shuffle batches and split into ``(train, holdout)``."""
    if not batches:
        return [], []
    frac = float(holdout_frac)
    if not 0.0 < frac < 1.0:
        raise ValueError("holdout_frac must be in (0, 1)")
    shuffled = list(batches)
    random.Random(int(seed)).shuffle(shuffled)
    n_hold = max(1, int(len(shuffled) * frac))
    if len(shuffled) > 1:
        n_hold = min(n_hold, len(shuffled) - 1)
    holdout = shuffled[:n_hold]
    train = shuffled[n_hold:] if len(shuffled) > n_hold else list(shuffled)
    return train, holdout
