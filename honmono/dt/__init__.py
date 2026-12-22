"""Distributed training of one shared detector per lane (mechanism 1.5.0-dt).

See docs/distributed_training.md. Imports are lazy so lightweight modules
(allowlist, windows, store) work without torch installed.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "FileStore",
    "GlobalState",
    "UpdateManifest",
    "WindowConfig",
    "aggregate_updates",
    "build_global_serving_manifest",
    "check_regression",
    "holdout_mcc",
    "in_put_phase",
    "load_global",
    "load_update",
    "pull_latest_global",
    "run_miner_window",
    "run_miner_windows_offline",
    "run_round",
    "run_validator_window",
    "save_delta_update",
    "save_global",
    "score_update",
    "should_serve_global",
    "sync_phase",
    "write_global_serving",
]


def __getattr__(name: str) -> Any:
    if name == "FileStore":
        from honmono.dt.store import FileStore

        return FileStore
    if name == "GlobalState":
        from honmono.dt.state import GlobalState

        return GlobalState
    if name in {"load_global", "save_global"}:
        from honmono.dt import state as _state

        return getattr(_state, name)
    if name in {"UpdateManifest", "load_update", "save_delta_update"}:
        from honmono.dt import update as _update

        return getattr(_update, name)
    if name in {"WindowConfig", "in_put_phase", "sync_phase"}:
        from honmono.dt import windows as _windows

        return getattr(_windows, name)
    if name == "aggregate_updates":
        from honmono.dt.aggregate import aggregate_updates

        return aggregate_updates
    if name in {"check_regression", "holdout_mcc"}:
        from honmono.dt import regression as _regression

        return getattr(_regression, name)
    if name == "score_update":
        from honmono.dt.score import score_update

        return score_update
    if name == "run_round":
        from honmono.dt.round import run_round

        return run_round
    if name in {"run_miner_window", "run_miner_windows_offline"}:
        from honmono.dt import miner_loop as _miner

        return getattr(_miner, name)
    if name == "run_validator_window":
        from honmono.dt.validator_loop import run_validator_window

        return run_validator_window
    if name == "pull_latest_global":
        from honmono.dt.sync_global import pull_latest_global

        return pull_latest_global
    if name in {"build_global_serving_manifest", "should_serve_global", "write_global_serving"}:
        from honmono.dt import serving_bridge as _serving

        return getattr(_serving, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
