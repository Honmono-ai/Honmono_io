"""Miner put-window loop: sync θ_{t}, train shard, put update, emit dt1."""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from honmono.chain.commitments import DtUpdateCommitment
from honmono.core.lanes import Lane
from honmono.dt.store import FileStore
from honmono.dt.sync_global import pull_latest_global
from honmono.dt.train_local import train_local
from honmono.dt.windows import WindowConfig, in_put_phase, window_index


def _push_miner_update(
    store: FileStore,
    lane: str,
    round_index: int,
    hotkey: str,
    *,
    src_dir: Path | None = None,
) -> str:
    """Upload a locally stored update to the miner-hosted repo (reveal)."""
    from honmono.dt.constants import DT_MINER_HF_REPO, DT_MINER_HF_TOKEN
    from honmono.dt.hf_store import HfDtStore

    miner_repo = (DT_MINER_HF_REPO or "").strip()
    if not miner_repo:
        return ""
    src = Path(src_dir) if src_dir is not None else store._update_dir(lane, int(round_index), hotkey)  # noqa: SLF001
    if not src.is_dir():
        return ""
    miner_hf = HfDtStore(store, repo=miner_repo, token=DT_MINER_HF_TOKEN or None)
    return miner_hf.push_update(lane, int(round_index), hotkey, src).as_uri()


def reveal_miner_update(
    *,
    store: FileStore,
    lane: Lane,
    hotkey: str,
    round_index: int,
    expected_digest: str = "",
    src_dir: Path | None = None,
) -> dict[str, Any]:
    """After the put deadline, publish the EXACT committed update bytes (D7/F2)."""
    from honmono.dt.update import compute_update_digest

    lane = Lane.parse(lane)
    committed = store.get_committed_update(lane.value, int(round_index), hotkey)
    if src_dir is not None and Path(src_dir).is_dir():
        path = Path(src_dir)
    elif committed is not None and committed.is_dir():
        path = committed
    else:
        path = store._update_dir(lane.value, int(round_index), hotkey)  # noqa: SLF001
    if not path.is_dir():
        return {"status": "wait", "reason": "nothing_to_reveal", "round": int(round_index)}
    digest_file = path / "digest"
    digest = digest_file.read_text(encoding="utf-8").strip() if digest_file.is_file() else ""
    try:
        actual_digest = compute_update_digest(path, require_manifest=True)
        if actual_digest:
            digest = actual_digest
    except Exception:  # noqa: BLE001
        pass
    wanted = (expected_digest or "").strip()
    if wanted and digest and digest != wanted:
        return {
            "status": "error",
            "reason": "digest_mismatch",
            "round": int(round_index),
            "digest": digest,
            "expected_digest": wanted,
        }
    try:
        hf_uri = _push_miner_update(
            store, lane.value, int(round_index), hotkey, src_dir=path,
        )
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "error",
            "reason": "reveal_failed",
            "error": str(exc),
            "round": int(round_index),
            "digest": digest,
        }
    return {
        "status": "revealed" if hf_uri else "committed",
        "round": int(round_index),
        "digest": digest,
        "hf_uri": hf_uri,
        "hotkey": hotkey,
    }


def _allow_synthetic_train() -> bool:
    import os

    raw = (os.environ.get("HONMONO_DT_ALLOW_SYNTHETIC") or "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _training_batches(
    lane: Lane,
    uid: int,
    round_index: int,
    *,
    window: int = 0,
    max_items: int | None = None,
    item_offset: int = 0,
):
    from honmono.dt.data import training_batches_for_miner_with_meta

    return training_batches_for_miner_with_meta(
        lane, uid=int(uid), round_index=int(round_index),
        batch_size=4, size=512, allow_synthetic=_allow_synthetic_train(),
        include_masks=True,
        window_index=int(window),
        max_items=max_items,
        item_offset=int(item_offset),
    )


def run_miner_window(
    *,
    store: FileStore,
    lane: Lane,
    hotkey: str,
    uid: int,
    block: int,
    window_cfg: WindowConfig,
    steps: int = 20,
    device: str = "cpu",
    commit_callback: Callable[[str], None] | None = None,
    lr: float = 1e-3,
    batches=None,
    preferred_round: int | None = None,
    preferred_digest: str | None = None,
    continue_training: bool = False,
) -> dict[str, Any]:
    """One put-phase train tick for a miner. Returns status wait|ok|error.

    Always rebases onto the latest published global before training so the
    miner is not left on a stale θ (digest sync gate + better LossScore).
    Live miners set ``continue_training`` so later put ticks keep training
    from the local working checkpoint instead of restarting from θ.
    """
    lane = Lane.parse(lane)
    if not in_put_phase(block, window_cfg):
        # Still refresh local weights during wait so the next put starts current.
        try:
            synced = pull_latest_global(
                store, lane, preferred_round=preferred_round, preferred_digest=preferred_digest,
            )
            lag = 0
            if preferred_round is not None:
                lag = max(0, int(preferred_round) - int(synced.round_index))
            return {
                "status": "caught_up" if synced.refreshed and lag == 0 else "wait",
                "block": int(block),
                "reason": "not_put_phase",
                "round": synced.round_index,
                "preferred_round": preferred_round,
                "lag": lag,
                "global_digest": synced.digest,
                "synced": True,
                "sync_source": synced.source,
                "refreshed": synced.refreshed,
            }
        except FileNotFoundError:
            return {"status": "wait", "block": int(block), "reason": "not_put_phase"}

    try:
        synced = pull_latest_global(
            store, lane, preferred_round=preferred_round, preferred_digest=preferred_digest,
        )
    except FileNotFoundError:
        return {"status": "error", "reason": "missing_global"}

    global_state = synced.state
    round_index = int(global_state.round_index)
    widx = window_index(block, window_cfg)

    start_weights = None
    prior_steps = 0
    prior_effective_samples = 0
    if continue_training:
        work = store.load_miner_work(
            lane.value, hotkey, widx, global_digest=global_state.digest,
        )
        if work is not None:
            start_weights = work["weights"]
            prior_steps = int((work.get("meta") or {}).get("steps") or 0)
            prior_effective_samples = int(
                (work.get("meta") or {}).get("effective_samples") or 0
            )

    trained_datasets: tuple[str, ...] | None = None
    dataset_counts: dict[str, int] | None = None
    dataset_fingerprints: dict[str, str] | None = None
    if batches is not None:
        train_batches = batches
    else:
        from honmono.dt.data import MissingLaneDatasetsError

        try:
            # Decode only the exact balanced slice needed for this tick's steps to prevent OOM
            # on full multi-dataset lanes while sweeping all datasets across continued ticks.
            tick_max_items = max(16, int(steps) * 4)
            train_batches, ds_used, ds_counts, ds_fps = _training_batches(
                lane,
                int(uid),
                round_index,
                window=widx,
                max_items=tick_max_items,
                item_offset=prior_effective_samples,
            )
            if ds_used:
                trained_datasets = ds_used
            if ds_counts:
                dataset_counts = ds_counts
            if ds_fps:
                dataset_fingerprints = ds_fps
        except MissingLaneDatasetsError as exc:
            return {
                "status": "error",
                "reason": "missing_lane_datasets",
                "missing_datasets": list(exc.missing),
                "undersized_datasets": {
                    k: {"loaded": v[0], "min_required": v[1]}
                    for k, v in exc.undersized.items()
                },
                "error": str(exc),
                "round": round_index,
            }
        except FileNotFoundError:
            return {"status": "error", "reason": "no_training_data", "round": round_index}

    with tempfile.TemporaryDirectory(prefix="honmono-dt-miner-") as tmp:
        out = Path(tmp) / "update"
        update = train_local(
            global_state,
            train_batches,
            out=out,
            hotkey=hotkey,
            steps=int(steps),
            lr=lr,
            device=device,
            start_weights=start_weights,
            datasets=trained_datasets,
            dataset_counts=dataset_counts,
            dataset_fingerprints=dataset_fingerprints,
            prior_steps=prior_steps,
            prior_effective_samples=prior_effective_samples,
        )
        from honmono.dt.constants import DT_MINER_HF_REPO
        from honmono.dt.update import compute_update_digest

        content_digest = compute_update_digest(out, require_manifest=True)
        miner_repo = (DT_MINER_HF_REPO or "").strip()
        commitment = DtUpdateCommitment.for_update(
            lane.value, round_index, content_digest, repo=miner_repo, window=widx,
        ).encode()
        # Commit–reveal (D7/V1/V9): digest covers weights + manifest and is scoped to window.
        # Commit before replacing FileStore so a late tick cannot overwrite the last
        # committed update if the put phase closes while this tick is still training.
        if commit_callback is not None:
            commit_callback(commitment)
        stored = store.put_update(lane.value, round_index, hotkey, out)
        if stored:
            content_digest = stored
        if continue_training:
            local = {
                key: (global_state.weights[key].float() + update.tensors[key].float()).cpu()
                for key in global_state.weights
            }
            store.save_miner_work(
                lane.value,
                hotkey,
                widx,
                weights=local,
                global_digest=global_state.digest,
                steps=prior_steps + int(steps),
                digest=content_digest,
                effective_samples=int(update.manifest.effective_samples or 0),
            )

    hf_uri = ""
    live_commit_reveal = commit_callback is not None
    if not live_commit_reveal:
        try:
            hf_uri = _push_miner_update(store, lane.value, round_index, hotkey)
        except Exception as exc:  # noqa: BLE001 - local put already succeeded
            hf_uri = f"error:{exc}"

    lag = 0
    if preferred_round is not None:
        lag = max(0, int(preferred_round) - int(round_index))
    return {
        "status": "ok",
        "hotkey": hotkey,
        "uid": int(uid),
        "round": round_index,
        "preferred_round": preferred_round,
        "lag": lag,
        "window": widx,
        "block": int(block),
        "global_digest": global_state.digest,
        "digest": content_digest,
        "commitment": commitment,
        "update_kind": update.manifest.kind,
        "datasets": list(update.manifest.datasets or ()),
        "dataset_counts": dict(update.manifest.dataset_counts or {}),
        "train_steps": update.manifest.train_steps,
        "effective_samples": update.manifest.effective_samples,
        "hf_uri": hf_uri,
        "steps": prior_steps + int(steps),
        "continued": bool(continue_training and prior_steps),
        "synced": True,
        "sync_source": synced.source,
        "refreshed": synced.refreshed,
        "caught_up": bool(synced.refreshed),
    }


def run_miner_windows_offline(
    *,
    store: FileStore,
    lane: Lane,
    miners: list[dict[str, Any]],
    windows: int,
    window_cfg: WindowConfig | None = None,
    steps: int = 20,
    device: str = "cpu",
    put_block_offset: int = 0,
) -> list[dict[str, Any]]:
    """Simulate N put windows without chain. ``miners`` = [{hotkey, uid, steps?}]."""
    cfg = window_cfg or WindowConfig()
    lane = Lane.parse(lane)
    reports: list[dict[str, Any]] = []
    for w in range(int(windows)):
        block = w * cfg.window_blocks + int(put_block_offset)
        for miner in miners:
            report = run_miner_window(
                store=store,
                lane=lane,
                hotkey=str(miner["hotkey"]),
                uid=int(miner["uid"]),
                block=block,
                window_cfg=cfg,
                steps=int(miner.get("steps", steps)),
                device=device,
                lr=float(miner.get("lr", 1e-3)),
            )
            reports.append(report)
    return reports
