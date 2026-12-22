"""Mentor-stack telemetry: Prometheus metrics + optional Weights & Biases.

Templar/Covenant-style: scrape ``/metrics`` with Prometheus, visualize in Grafana.
WandB is optional for per-window train curves (``HONMONO_DT_WANDB=1``).
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any

log = logging.getLogger("honmono.dt.telemetry")

_PROM = None
_SERVER_STARTED = False
_LOCK = threading.Lock()


def _enabled() -> bool:
    return (os.environ.get("HONMONO_DT_PROMETHEUS") or "1").strip().lower() not in {
        "0", "false", "no", "off",
    }


def _wandb_enabled() -> bool:
    return (os.environ.get("HONMONO_DT_WANDB") or "").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _prom():
    global _PROM
    if _PROM is not None:
        return _PROM
    if not _enabled():
        return None
    try:
        from prometheus_client import Counter, Gauge, Histogram, Info
    except ImportError:
        log.warning("prometheus_client not installed — pip install 'honmono[telemetry]'")
        return None

    class _M:
        info = Info("honmono_dt", "Honmono distributed-training build")
        window_total = Counter(
            "honmono_dt_windows_total",
            "Validator/miner window ticks",
            ["role", "status"],
        )
        published = Counter(
            "honmono_dt_published_total",
            "Globals published after consensus",
            ["lane"],
        )
        holdout_mcc = Gauge(
            "honmono_dt_holdout_mcc",
            "Holdout MCC (parent or next)",
            ["lane", "which"],
        )
        miner_score = Gauge(
            "honmono_dt_miner_score",
            "LossScore for a miner (metagraph uid + hotkey)",
            ["lane", "uid", "hotkey"],
        )
        miner_share = Gauge(
            "honmono_dt_miner_share",
            "Gauntlet payout share (metagraph uid + hotkey)",
            ["lane", "uid", "hotkey"],
        )
        miners_scored = Gauge(
            "honmono_dt_miners_scored",
            "Miners scored in window",
            ["lane"],
        )
        miners_paid = Gauge(
            "honmono_dt_miners_paid",
            "Miners with positive share",
            ["lane"],
        )
        miners_blocked = Gauge(
            "honmono_dt_miners_blocked",
            "Miners blocked by allowlist",
            ["lane"],
        )
        round_index = Gauge(
            "honmono_dt_round",
            "Current global round index",
            ["lane"],
        )
        train_steps = Histogram(
            "honmono_dt_miner_train_steps",
            "Local train steps per put window",
            ["lane"],
            buckets=(1, 4, 8, 16, 32, 64, 128, 256, 512),
        )
        consensus = Counter(
            "honmono_dt_consensus_total",
            "Consensus outcomes",
            ["lane", "result"],
        )
        pending_merge_drops = Counter(
            "honmono_dt_pending_merge_drops_total",
            "Local pending merges dropped after peer-backed mismatch strikes",
            ["lane"],
        )

    _PROM = _M()
    try:
        from honmono import __version__

        _PROM.info.info({"version": __version__, "mechanism": "1.5.0-dt"})
    except Exception:  # noqa: BLE001
        pass
    return _PROM


def start_metrics_server(port: int | None = None) -> int | None:
    """Expose Prometheus ``/metrics`` (default ``HONMONO_DT_METRICS_PORT`` or 9108)."""
    global _SERVER_STARTED
    if not _enabled():
        return None
    m = _prom()
    if m is None:
        return None
    with _LOCK:
        if _SERVER_STARTED:
            return int(os.environ.get("HONMONO_DT_METRICS_PORT") or 9108)
        try:
            from prometheus_client import start_http_server
        except ImportError:
            return None
        chosen = int(port if port is not None else (os.environ.get("HONMONO_DT_METRICS_PORT") or 9108))
        try:
            start_http_server(chosen)
            _SERVER_STARTED = True
            log.info("Prometheus metrics on :%s/metrics", chosen)
            return chosen
        except OSError as exc:
            log.warning("metrics server failed on %s: %s", chosen, exc)
            return None


def record_validator_window(report: dict[str, Any]) -> None:
    m = _prom()
    if m is None:
        return
    lane = str(report.get("lane") or "scan")
    status = str(report.get("status") or "ok")
    m.window_total.labels(role="validator", status=status).inc()
    m.round_index.labels(lane=lane).set(float(report.get("round") or 0))
    if report.get("parent_mcc") is not None:
        m.holdout_mcc.labels(lane=lane, which="parent").set(float(report["parent_mcc"]))
    if report.get("next_mcc") is not None:
        m.holdout_mcc.labels(lane=lane, which="next").set(float(report["next_mcc"]))
    if report.get("published"):
        m.published.labels(lane=lane).inc()
    consensus = str(report.get("consensus") or status)
    m.consensus.labels(lane=lane, result=consensus).inc()

    scores = report.get("scores") or {}
    shares = report.get("shares") or {}
    uids = report.get("uids") or {}
    if not isinstance(uids, dict):
        uids = {}

    def _uid_label(hotkey: str, explicit: Any = None) -> str:
        if explicit is not None and str(explicit).strip() != "":
            return str(int(explicit)) if str(explicit).lstrip("-").isdigit() else str(explicit)
        raw = uids.get(hotkey)
        if raw is None:
            return ""
        try:
            return str(int(raw))
        except (TypeError, ValueError):
            return str(raw)

    if isinstance(scores, dict):
        for hk, score in scores.items():
            label = str(hk)[:64]
            m.miner_score.labels(lane=lane, uid=_uid_label(label), hotkey=label).set(float(score))
        m.miners_scored.labels(lane=lane).set(len(scores))
    elif isinstance(scores, list):
        for row in scores:
            if not isinstance(row, dict):
                continue
            hk = str(row.get("hotkey") or "")[:64]
            m.miner_score.labels(
                lane=lane, uid=_uid_label(hk, row.get("uid")), hotkey=hk,
            ).set(float(row.get("score") or 0))
        m.miners_scored.labels(lane=lane).set(len(scores))

    paid = 0
    if isinstance(shares, dict):
        for hk, share in shares.items():
            label = str(hk)[:64]
            val = float(share)
            m.miner_share.labels(lane=lane, uid=_uid_label(label), hotkey=label).set(val)
            if val > 0:
                paid += 1
    m.miners_paid.labels(lane=lane).set(paid)
    blocked = report.get("blocked") or []
    m.miners_blocked.labels(lane=lane).set(len(blocked))

    _wandb_log("validator", report)


def record_pending_merge_drop(
    lane: str,
    *,
    round_index: int,
    max_diff: float,
    windows: list[int],
) -> None:
    """Record a peer-backed pending-merge drop in Prometheus + WandB telemetry (I1)."""
    m = _prom()
    if m is not None:
        m.pending_merge_drops.labels(lane=str(lane)).inc()
    _wandb_log(
        "validator",
        {
            "lane": str(lane),
            "status": "pending_merge_dropped",
            "round": int(round_index),
            "max_diff": float(max_diff),
            "windows": len(windows),
        },
    )


def record_miner_window(report: dict[str, Any]) -> None:
    m = _prom()
    if m is None:
        return
    lane = str(report.get("lane") or "scan")
    status = str(report.get("status") or "ok")
    m.window_total.labels(role="miner", status=status).inc()
    if report.get("round") is not None:
        m.round_index.labels(lane=lane).set(float(report["round"]))
    steps = report.get("steps")
    if steps is not None:
        m.train_steps.labels(lane=lane).observe(float(steps))
    _wandb_log("miner", report)


def _wandb_log(role: str, report: dict[str, Any]) -> None:
    if not _wandb_enabled():
        return
    try:
        import wandb
    except ImportError:
        log.warning("wandb not installed — pip install wandb")
        return
    run = getattr(wandb, "run", None)
    if run is None:
        project = os.environ.get("HONMONO_DT_WANDB_PROJECT") or "honmono-dt"
        wandb.init(project=project, name=f"{role}-{report.get('lane', 'scan')}", reinit=True)
    payload = {
        f"{role}/status": str(report.get("status") or ""),
        f"{role}/round": float(report.get("round") or 0),
    }
    if report.get("parent_mcc") is not None:
        payload[f"{role}/parent_mcc"] = float(report["parent_mcc"])
    if report.get("next_mcc") is not None:
        payload[f"{role}/next_mcc"] = float(report["next_mcc"])
    if report.get("published") is not None:
        payload[f"{role}/published"] = 1.0 if report["published"] else 0.0
    wandb.log(payload)
