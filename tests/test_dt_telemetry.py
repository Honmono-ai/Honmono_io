"""Prometheus telemetry records without needing a live HTTP scrape."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _prom_env(monkeypatch):
    monkeypatch.setenv("HONMONO_DT_PROMETHEUS", "1")
    monkeypatch.delenv("HONMONO_DT_WANDB", raising=False)


def test_record_validator_window_emits_gauges():
    prometheus_client = pytest.importorskip("prometheus_client")
    from honmono.dt import telemetry as tel

    tel.record_validator_window(
        {
            "lane": "scan",
            "status": "ok",
            "round": 2,
            "published": True,
            "consensus": "publish",
            "parent_mcc": 0.1,
            "next_mcc": 0.2,
            "scores": {"5A": 0.5},
            "shares": {"5A": 1.0},
            "blocked": [],
        }
    )
    body = prometheus_client.generate_latest().decode()
    assert "honmono_dt_holdout_mcc" in body
    assert "honmono_dt_miner_share" in body
