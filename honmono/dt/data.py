"""UID-seeded data assignment and page/batch loading for distributed training."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Sequence

import torch

from honmono.core.lanes import Lane
from honmono.starter.common import TrainItem


def real_items_for_lane(
    lane: Lane,
    *,
    uid: int,
    round_index: int,
    split: str = "train",
) -> list[TrainItem]:
    """Load mixed real corpora for ``lane``, then take this miner's shard."""
    from honmono.dt.datasets import Split, load_mixed, prefer_real_data

    try:
        split_enum = Split(split)
    except ValueError:
        split_enum = Split.TRAIN
    samples = load_mixed(lane=Lane.parse(lane), split=split_enum)
    if not samples:
        if prefer_real_data():
            raise FileNotFoundError(
                "HONMONO_DT_REQUIRE_REAL_DATA set (or corpora mounted) but no samples "
                f"for lane={Lane.parse(lane).value}. Set HONMONO_DATA_ROOT or "
                "HONMONO_DS_* paths."
            )
        return []
    shard = assign_shard(uid, round_index)
    n_shards = 16
    # Stable shard by sample id hash
    owned: list[TrainItem] = []
    for sample in samples:
        digest = hashlib.sha256(f"{sample.dataset}:{sample.sample_id}".encode()).digest()
        if int.from_bytes(digest[:8], "big") % n_shards == shard:
            owned.append(sample.to_train_item())
    # If shard empty (tiny corpus), give everyone a round-robin slice.
    if not owned:
        ordered = [s.to_train_item() for s in samples]
        owned = ordered[shard::n_shards] or ordered
    return owned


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
) -> list[tuple]:
    """Prefer real mixed corpora; optional synthetic fallback for CI."""
    from honmono.dt.datasets import prefer_real_data

    items = real_items_for_lane(lane, uid=uid, round_index=round_index)
    if items:
        batches = batches_from_items(
            items,
            batch_size=batch_size,
            size=size,
            seed=int(uid) + int(round_index) * 17 + int(window_index) * 1_009,
            include_masks=include_masks,
        )
        if batches:
            return batches
    if prefer_real_data() or not allow_synthetic:
        raise FileNotFoundError("no real training batches available")
    return synthetic_task_batches(
        lane,
        n=4,
        batch=batch_size,
        size=min(size, 64),
        seed=int(uid) + int(round_index) + int(window_index) * 31,
    )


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


def poc_batches_for_uid(
    lane: Lane,
    *,
    uid: int,
    round_index: int,
    batch_size: int = 4,
    size: int | None = None,
    n_batches: int | None = None,
    allow_synthetic: bool = False,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], list[tuple[torch.Tensor, torch.Tensor]], str]:
    """Return ``(assigned_batches, random_batches, source)`` for Templar-style PoC (V7)."""
    from honmono.dt.constants import DT_HOLDOUT_SECRET, DT_POC_BATCHES, DT_POC_SIZE

    eff_size = int(DT_POC_SIZE if size is None else size)
    eff_batches = max(1, int(DT_POC_BATCHES if n_batches is None else n_batches))
    assigned_id, random_id = poc_shards(uid, round_index, secret=DT_HOLDOUT_SECRET)
    assigned_items = items_for_shard(lane, shard=assigned_id, round_index=round_index)
    random_items = items_for_shard(lane, shard=random_id, round_index=round_index)
    assigned = batches_from_items(
        assigned_items,
        batch_size=batch_size,
        size=eff_size,
        seed=assigned_id * 10_007 + int(round_index),
    )[:eff_batches]
    random_b = batches_from_items(
        random_items,
        batch_size=batch_size,
        size=eff_size,
        seed=random_id * 10_007 + int(round_index) + 1,
    )[:eff_batches]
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


def _load_item_tensor(item: TrainItem, size: int) -> torch.Tensor | None:
    """Load one TrainItem image as uint8 CHW ``(3, size, size)``.

    Uses PIL; falls back to ``None`` if vision deps fail (caller skips).
    Prefer ``honmono.media.page`` decode for PDFs when available.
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
) -> list[tuple]:
    """Load images via PIL/torch into ``(pixels uint8 NCHW, labels float)`` batches.

    When ``include_masks`` is set, each batch is
    ``(pixels, labels, masks NxHxW, has_mask N)`` so D15 can score location.
    Items that fail to load are skipped. If torch vision / PIL load fails for
    every item, returns an empty list (callers should fall back to synthetic).
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    rng = random.Random(int(seed))
    ordered = list(items)
    rng.shuffle(ordered)

    tensors: list[torch.Tensor] = []
    labels: list[float] = []
    masks: list[torch.Tensor] = []
    has_mask: list[float] = []
    for item in ordered:
        tensor = _load_item_tensor(item, size)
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
