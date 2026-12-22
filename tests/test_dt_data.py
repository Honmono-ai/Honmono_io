"""UID-seeded shards and learnable synthetic task batches."""

from pathlib import Path

import torch

from honmono.core.lanes import Lane
from honmono.dt.data import (
    assign_shard,
    batches_from_items,
    poc_shards,
    split_train_holdout,
    synthetic_task_batches,
)
from honmono.dt.score import score_update
from honmono.dt.state import init_global
from honmono.dt.train_local import train_local
from honmono.starter.common import TrainItem


def test_assign_shard_deterministic():
    a = assign_shard(3, 10, n_shards=16)
    b = assign_shard(3, 10, n_shards=16)
    assert a == b
    assert 0 <= a < 16
    # Different uid or round usually differs (not guaranteed, but likely).
    assert assign_shard(3, 11, n_shards=16) != a or assign_shard(4, 10, n_shards=16) != a


def test_poc_shards_distinct():
    assigned, random_shard = poc_shards(5, 2, n_shards=8)
    assert assigned != random_shard
    assert 0 <= assigned < 8
    assert 0 <= random_shard < 8
    assert poc_shards(5, 2, n_shards=8) == (assigned, random_shard)


def test_split_train_holdout():
    batches = synthetic_task_batches(Lane.SCAN, n=6, batch=2, size=32, seed=1)
    train, hold = split_train_holdout(batches, holdout_frac=0.3, seed=0)
    assert len(train) + len(hold) == len(batches)
    assert len(hold) >= 1
    assert len(train) >= 1


def test_synthetic_task_batches_improves_after_train(tmp_path: Path):
    """Honest SGD on planted signal should drop holdout BCE or raise MCC."""
    improved = False
    last = None
    for seed in (11, 22, 33, 44, 55):
        global_dir = tmp_path / f"g_{seed}"
        state = init_global(Lane.SCAN, global_dir, seed=seed)
        all_batches = synthetic_task_batches(
            Lane.SCAN, n=8, batch=4, size=64, seed=seed + 100, signal_strength=0.5,
        )
        train, holdout = split_train_holdout(all_batches, holdout_frac=0.25, seed=seed)
        train_with_masks = [
            (pix, lab, torch.zeros(pix.shape[0], pix.shape[2], pix.shape[3]), torch.ones(pix.shape[0]))
            for pix, lab in train
        ]
        upd = train_local(
            state,
            train_with_masks,
            out=tmp_path / f"u_{seed}",
            hotkey="miner",
            steps=40,
            device="cpu",
            lr=5e-3,
        )
        scored = score_update(state, upd, holdout, device="cpu")
        last = scored
        if scored.score > 0.0 or scored.mcc_delta > 0.0 or scored.loss_after < scored.loss_before:
            improved = True
            break
    assert improved, (
        f"expected holdout BCE drop or MCC improve; last={last}"
    )


def test_batches_from_items_empty_or_loads(tmp_path: Path):
    # No real images → empty list (graceful).
    missing = [
        TrainItem(tmp_path / "missing.png", 0),
        TrainItem(tmp_path / "gone.jpg", 1),
    ]
    assert batches_from_items(missing, batch_size=2, size=32, seed=0) == []

    # Tiny RGB PNG should load when PIL is available.
    try:
        from PIL import Image
    except ImportError:
        return
    path = tmp_path / "page.png"
    Image.new("RGB", (48, 48), color=(120, 40, 40)).save(path)
    items = [TrainItem(path, 1), TrainItem(path, 0), TrainItem(path, 1)]
    batches = batches_from_items(items, batch_size=2, size=32, seed=1)
    assert len(batches) >= 1
    pixels, labels = batches[0]
    assert pixels.dtype == torch.uint8
    assert pixels.ndim == 4
    assert labels.ndim == 1
