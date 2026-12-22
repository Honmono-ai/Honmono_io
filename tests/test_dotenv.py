"""CLI .env loading must not override a live process environment."""

from __future__ import annotations

from pathlib import Path

from honmono.core.dotenv import load_project_env


def test_load_project_env_sets_missing_keys(tmp_path: Path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "HONMONO_NETUID=737\n# comment\nHONMONO_NETWORK=test\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("HONMONO_NETUID", raising=False)
    monkeypatch.setenv("HONMONO_NETWORK", "finney")
    loaded = load_project_env(env_file)
    assert loaded == env_file
    import os

    assert os.environ["HONMONO_NETUID"] == "737"
    assert os.environ["HONMONO_NETWORK"] == "finney"
