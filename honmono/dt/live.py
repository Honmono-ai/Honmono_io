"""Continuous miner DT ticks driven by block height + FileStore.

The validator loop is packaged in the compiled validator Docker image
(``bateesa/validatot:latest``).
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any

from honmono.chain.client import Chain
from honmono.chain.commitments import DtMultiUpdateCommitment
from honmono.core.lanes import Lane
from honmono.dt.constants import (
    DT_FINAL_COMMIT_BLOCKS,
    DT_HF_REPO,
    DT_MIN_COMMIT_INTERVAL_BLOCKS,
    DT_MINER_HF_REPO,
    DT_PUT_BLOCKS,
    DT_REVEAL_BLOCKS,
    DT_UPDATE_BLOCKS,
    DT_WINDOW_BLOCKS,
)
from honmono.dt.miner_loop import reveal_miner_update, run_miner_window
from honmono.dt.state import init_global
from honmono.dt.store import FileStore
from honmono.dt.sync_global import (
    preferred_global_from_chain,
    pull_latest_global,
    resolve_miner_uid,
)
from honmono.dt.windows import (
    WindowConfig,
    in_put_phase,
    in_submit_phase,
    in_update_phase,
    put_deadline,
    window_index,
)

log = logging.getLogger("honmono.dt.live")

_VALIDATOR_IMAGE_MSG = (
    "Validator execution runs inside the compiled validator Docker image "
    "(bateesa/validatot:latest). Run `honmono validator run` or `./scripts/run_validator.sh`."
)


def default_window_config() -> WindowConfig:
    return WindowConfig(
        window_blocks=DT_WINDOW_BLOCKS,
        put_blocks=DT_PUT_BLOCKS,
        update_blocks=DT_UPDATE_BLOCKS,
        reveal_blocks=DT_REVEAL_BLOCKS,
    )


def _read_commitments_strict(chain: Chain) -> tuple[bool, list]:
    """Read on-chain commitments without swallowing chain failures (L1)."""
    try:
        return True, list(chain.commitments())
    except Exception as exc:  # noqa: BLE001
        log.warning("chain commitments read failed (will retry next tick): %s", exc)
        return False, []


def _put_deadline(block: int, cfg: WindowConfig) -> int:
    return put_deadline(window_index(block, cfg), cfg)


def ensure_global(store: FileStore, lane: Lane, *, seed: int = 0) -> None:
    try:
        store.get_global(lane.value)
    except FileNotFoundError:
        tmp = store.root / "_bootstrap"
        init_global(lane, tmp, seed=seed)
        store.put_global(lane.value, 0, tmp)
        log.info("bootstrapped global θ_0 for lane=%s", lane.value)


def _hf_repo_configured() -> bool:
    import os

    return bool((os.environ.get("HONMONO_DT_HF_REPO") or DT_HF_REPO or "").strip())


def _sync_miner_global(
    store: FileStore, lane: Lane, chain: Chain, *, window: int | None = None,
):
    """Pull published θ with window-boundary locking (Issue 3).

    Once window ``w`` has started on ``(round, digest)``, stay pinned to that exact model
    until window ``w + 1`` so a mid-window global update never invalidates in-flight work.
    """
    locked = (
        store.get_window_global(lane.value, int(window))
        if window is not None
        else None
    )
    if locked is not None:
        preferred, preferred_digest = locked
    else:
        announced = preferred_global_from_chain(chain, lane)
        preferred = None if announced is None else int(announced.round_index)
        preferred_digest = None if announced is None else str(announced.digest)
    try:
        synced = pull_latest_global(
            store, lane, preferred_round=preferred, preferred_digest=preferred_digest,
        )
        if window is not None and locked is None:
            store.lock_window_global(
                lane.value, int(window), round_index=synced.round_index, digest=synced.digest,
            )
        return synced, preferred
    except FileNotFoundError:
        if _hf_repo_configured():
            raise
        ensure_global(store, lane)
        synced = pull_latest_global(
            store, lane, preferred_round=preferred, preferred_digest=preferred_digest,
        )
        if window is not None and locked is None:
            store.lock_window_global(
                lane.value, int(window), round_index=synced.round_index, digest=synced.digest,
            )
        return synced, preferred


def should_commit_now(
    *,
    now_block: int,
    deadline_block: int,
    last_commit_block: int | None,
    min_interval_blocks: int = DT_MIN_COMMIT_INTERVAL_BLOCKS,
    final_window_blocks: int = DT_FINAL_COMMIT_BLOCKS,
    safety_margin_blocks: int | None = None,
) -> bool:
    """Quota-safe and deadline-safe commit cadence (V3/F2).

    Refuses to commit inside the final ``safety_margin_blocks`` (default 4 blocks) before
    ``deadline_block`` so an in-flight transaction never lands past the deadline and
    overwrites the miner's single 128-byte commitment slot.
    """
    from honmono.dt.constants import DT_COMMIT_SAFETY_MARGIN_BLOCKS

    margin = (
        int(DT_COMMIT_SAFETY_MARGIN_BLOCKS)
        if safety_margin_blocks is None
        else max(0, int(safety_margin_blocks))
    )
    remaining = int(deadline_block) - int(now_block)
    if remaining <= margin:
        return False
    if last_commit_block is None:
        return True
    if remaining <= int(final_window_blocks):
        return True
    return (int(now_block) - int(last_commit_block)) >= int(min_interval_blocks)


def flush_miner_multi_commit(
    *,
    chain: Chain,
    store: FileStore,
    hotkey: str,
    window: int,
    cfg: WindowConfig,
    force: bool = False,
) -> str | None:
    """Emit ONE combined multi-lane ``dt2`` commitment and snapshot committed files (V3/F2)."""
    from honmono.dt.constants import DT_COMMIT_SAFETY_MARGIN_BLOCKS

    state = store.miner_commit_state(hotkey, window)
    lanes_raw = state.get("lanes") or {}
    if not lanes_raw:
        return None
    now = chain.block()
    if not in_put_phase(now, cfg):
        return None
    deadline = put_deadline(window, cfg)
    eff_margin = min(int(DT_COMMIT_SAFETY_MARGIN_BLOCKS), max(1, int(cfg.put_blocks) // 4))
    # F2: NEVER risk overwriting a good commit in the final blocks before put_deadline.
    if int(deadline) - int(now) <= eff_margin:
        log.info(
            "skipping dt2 commit inside safety margin window=%s block=%s deadline=%s margin=%s",
            window, now, deadline, eff_margin,
        )
        return None
    lanes_map: dict[str, tuple[int, str]] = {
        str(ln): (int(info["round"]), str(info["digest"]))
        for ln, info in lanes_raw.items()
        if isinstance(info, dict) and info.get("digest")
    }
    if not lanes_map:
        return None
    repo = (DT_MINER_HF_REPO or "").strip()
    payload = DtMultiUpdateCommitment.for_lanes(
        window=window, repo=repo, lanes=lanes_map,
    ).encode()
    if payload == str(state.get("last_payload") or ""):
        return None
    last_block = state.get("last_commit_block")
    if not force and not should_commit_now(
        now_block=now,
        deadline_block=deadline,
        last_commit_block=None if last_block is None else int(last_block),
        safety_margin_blocks=eff_margin,
    ):
        return None
    chain.commit(payload)
    # F2: Snapshot the exact committed update files per lane so subsequent training ticks
    # cannot overwrite what will be uploaded during reveal.
    committed_lanes: dict[str, dict[str, Any]] = {}
    for ln, (r_idx, dig) in lanes_map.items():
        src = store._update_dir(ln, int(r_idx), hotkey)  # noqa: SLF001
        if src.is_dir():
            store.put_committed_update(ln, int(r_idx), hotkey, src)
        committed_lanes[ln] = {"round": int(r_idx), "digest": str(dig)}
        store.mark_miner(
            "put",
            ln,
            hotkey,
            window,
            {"round": int(r_idx), "digest": str(dig), "commitment": payload},
        )
    state["last_payload"] = payload
    state["last_commit_block"] = int(now)
    state["commit_count"] = int(state.get("commit_count") or 0) + 1
    state["committed_lanes"] = committed_lanes
    store.save_miner_commit_state(hotkey, window, state)
    log.info(
        "committed multi-lane dt2 window=%s lanes=%s block=%s count=%s",
        window, sorted(lanes_map), now, state["commit_count"],
    )
    return payload


def miner_tick(
    *,
    chain: Chain,
    store: FileStore,
    lane: Lane,
    hotkey: str,
    uid: int | None = None,
    window_cfg: WindowConfig | None = None,
    steps: int = 20,
    device: str = "cpu",
    write_chain: bool = True,
    defer_commit: bool = False,
) -> dict[str, Any]:
    """Every tick: rebase onto latest θ. While live in put, keep training and batch dt2 commits."""
    cfg = window_cfg or default_window_config()
    block = chain.block()
    widx = window_index(block, cfg)
    try:
        synced, preferred = _sync_miner_global(store, lane, chain, window=widx)
    except FileNotFoundError:
        return {"status": "error", "block": block, "role": "miner", "reason": "missing_global"}

    resolved_uid = int(uid) if uid is not None else resolve_miner_uid(chain, hotkey)

    if in_update_phase(block, cfg):
        return {
            "status": "updated" if synced.refreshed else "syncing",
            "block": block,
            "role": "miner",
            "uid": resolved_uid,
            "window": widx,
            "round": synced.round_index,
            "global_digest": synced.digest,
            "synced": True,
            "sync_source": synced.source,
            "refreshed": synced.refreshed,
        }

    if not in_put_phase(block, cfg):
        if in_submit_phase(block, cfg):
            prior = store.miner_mark("reveal", lane.value, hotkey, widx)
            if prior:
                return {
                    "status": "already_revealed",
                    "block": block,
                    "role": "miner",
                    "uid": resolved_uid,
                    "window": widx,
                    "round": synced.round_index,
                    "digest": prior.get("digest", ""),
                    "hf_uri": prior.get("hf_uri", ""),
                    "global_digest": synced.digest,
                    "synced": True,
                    "sync_source": synced.source,
                    "refreshed": synced.refreshed,
                }
            cstate = store.miner_commit_state(hotkey, widx)
            committed_info = (cstate.get("committed_lanes") or {}).get(lane.value)
            prior_put = store.miner_mark("put", lane.value, hotkey, widx)
            target_info = committed_info if isinstance(committed_info, dict) else prior_put
            if not target_info:
                return {
                    "status": "wait",
                    "reason": "nothing_to_reveal",
                    "block": block,
                    "role": "miner",
                    "uid": resolved_uid,
                    "window": widx,
                    "round": synced.round_index,
                    "global_digest": synced.digest,
                    "synced": True,
                    "sync_source": synced.source,
                    "refreshed": synced.refreshed,
                }
            target_round = int(target_info.get("round", synced.round_index))
            target_digest = str(target_info.get("digest") or "")
            committed_dir = store.get_committed_update(lane.value, target_round, hotkey)
            revealed = reveal_miner_update(
                store=store,
                lane=lane,
                hotkey=hotkey,
                round_index=target_round,
                expected_digest=target_digest,
                src_dir=committed_dir,
            )
            if revealed.get("status") in {"revealed", "committed"}:
                store.mark_miner(
                    "reveal", lane.value, hotkey, widx,
                    {
                        "digest": revealed.get("digest", ""),
                        "hf_uri": revealed.get("hf_uri", ""),
                        "round": target_round,
                    },
                )
            revealed.update(
                {
                    "block": block,
                    "role": "miner",
                    "uid": resolved_uid,
                    "window": widx,
                    "global_digest": synced.digest,
                    "synced": True,
                    "sync_source": synced.source,
                    "refreshed": synced.refreshed,
                }
            )
            return revealed
        return {
            "status": "wait",
            "block": block,
            "role": "miner",
            "uid": resolved_uid,
            "round": synced.round_index,
            "global_digest": synced.digest,
            "synced": True,
            "sync_source": synced.source,
            "refreshed": synced.refreshed,
        }

    prior_put = store.miner_mark("put", lane.value, hotkey, widx)

    # Guard against late puts while deferring actual on-chain commit to multi-lane dt2 flush (V3).
    def phase_guard(_payload: str) -> None:
        now = chain.block()
        if not in_put_phase(now, cfg):
            raise RuntimeError(
                f"put phase closed at block {now}; refusing late dt2 for window {widx}"
            )

    report = run_miner_window(
        store=store,
        lane=lane,
        hotkey=hotkey,
        uid=resolved_uid,
        block=block,
        window_cfg=cfg,
        steps=steps,
        device=device,
        commit_callback=phase_guard if write_chain else None,
        preferred_round=preferred if preferred is not None else synced.round_index,
        preferred_digest=synced.digest,
        continue_training=True,
    )
    if report.get("status") == "ok":
        # Record this lane's update into the shared per-window multi-lane state (V3).
        cstate = store.miner_commit_state(hotkey, widx)
        lanes_state = dict(cstate.get("lanes") or {})
        lanes_state[lane.value] = {
            "round": int(report.get("round") or 0),
            "digest": str(report.get("digest") or ""),
        }
        cstate["lanes"] = lanes_state
        store.save_miner_commit_state(hotkey, widx, cstate)

        committed_payload = report.get("commitment", "")
        if write_chain and not defer_commit:
            flushed = flush_miner_multi_commit(
                chain=chain, store=store, hotkey=hotkey, window=widx, cfg=cfg,
            )
            if flushed:
                committed_payload = flushed
                report["commitment"] = flushed
        elif not write_chain:
            # Offline / --no-chain-write mode: snapshot & mark immediately so local reveal works.
            r_idx = int(report.get("round") or 0)
            src = store._update_dir(lane.value, r_idx, hotkey)  # noqa: SLF001
            if src.is_dir():
                store.put_committed_update(lane.value, r_idx, hotkey, src)
            store.mark_miner(
                "put", lane.value, hotkey, widx,
                {
                    "round": r_idx,
                    "digest": report.get("digest", ""),
                    "commitment": committed_payload,
                    "steps": report.get("steps", steps),
                },
            )
        if prior_put:
            report["status"] = "training"
    report["role"] = "miner"
    report["uid"] = resolved_uid
    report["window"] = widx
    return report




def validator_tick(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Validator execution runs inside the compiled Docker image (bateesa/validatot:latest)."""
    del args, kwargs
    raise RuntimeError(_VALIDATOR_IMAGE_MSG)


def run_miner_live(
    *,
    chain: Chain,
    store: FileStore,
    lane: Lane | list[Lane],
    hotkey: str,
    uid: int | None = None,
    poll_seconds: int = 15,
    once: bool = False,
    **kwargs: Any,
) -> int:
    try:
        from honmono.dt.telemetry import start_metrics_server

        start_metrics_server()
    except Exception:  # noqa: BLE001
        pass
    lanes = list(lane) if isinstance(lane, list) else [Lane.parse(lane)]
    multi = len(lanes) > 1
    cfg = kwargs.get("window_cfg") or default_window_config()
    write_chain = bool(kwargs.get("write_chain", True))
    # Review 5 Low: fail fast before training if HONMONO_DT_MINER_HF_REPO overflows 128-byte dt2.
    miner_repo = (os.environ.get("HONMONO_DT_MINER_HF_REPO") or "").strip()
    if write_chain and miner_repo:
        from honmono.chain.commitments import MAX_DT2_REPO_CHARS, CommitmentError

        if len(miner_repo) > MAX_DT2_REPO_CHARS:
            raise CommitmentError(
                f"HONMONO_DT_MINER_HF_REPO {miner_repo!r} is {len(miner_repo)} chars; "
                f"must be <= {MAX_DT2_REPO_CHARS} chars to fit 3-lane 128-byte dt2 commitment."
            )
    while True:
        last_widx: int | None = None
        for current in lanes:
            try:
                report = miner_tick(
                    chain=chain,
                    store=store,
                    lane=current,
                    hotkey=hotkey,
                    uid=uid,
                    defer_commit=multi,
                    **kwargs,
                )
                if report.get("window") is not None:
                    last_widx = int(report["window"])
                log.info(
                    "miner tick: lane=%s %s uid=%s",
                    current.value, report.get("status"), report.get("uid"),
                )
                try:
                    from honmono.dt.telemetry import record_miner_window

                    record_miner_window({**report, "lane": current.value})
                except Exception:  # noqa: BLE001
                    pass
            except Exception:  # noqa: BLE001
                log.exception("miner tick failed lane=%s", current.value)
        # V3: Flush ONE combined multi-lane dt2 commitment after training all lanes.
        if multi and write_chain and last_widx is not None:
            try:
                flush_miner_multi_commit(
                    chain=chain, store=store, hotkey=hotkey, window=last_widx, cfg=cfg,
                )
            except Exception:  # noqa: BLE001
                log.exception("multi-lane dt2 commit flush failed")
        if once:
            return 0
        time.sleep(max(5, int(poll_seconds)))



def run_validator_live(*args: Any, **kwargs: Any) -> int:
    """Validator execution runs inside the compiled Docker image (bateesa/validatot:latest)."""
    del args, kwargs
    raise RuntimeError(_VALIDATOR_IMAGE_MSG)
