"""Admin allowlist gates gauntlet eligibility."""

from __future__ import annotations

from pathlib import Path

from honmono.dt.allowlist import Allowlist, load_allowlist, save_allowlist


def test_open_permits_all():
    al = Allowlist(mode="open")
    assert al.permits("5A")
    kept, blocked = al.filter_scores({"5A": 1.0, "5B": 0.5})
    assert blocked == []
    assert kept == {"5A": 1.0, "5B": 0.5}


def test_allow_mode_blocks_others(tmp_path: Path, monkeypatch):
    path = tmp_path / "al.json"
    save_allowlist(path, Allowlist(hotkeys={"5Good"}, mode="allow"))
    monkeypatch.delenv("HONMONO_DT_ALLOWLIST", raising=False)
    monkeypatch.setenv("HONMONO_DT_ALLOWLIST_PATH", str(path))
    al = load_allowlist()
    assert al.active
    assert al.permits("5Good")
    assert not al.permits("5Bad")
    kept, blocked = al.filter_scores({"5Good": 1.0, "5Bad": 2.0})
    assert "5Bad" in blocked
    assert "5Good" in kept


def test_deny_mode(tmp_path: Path, monkeypatch):
    path = tmp_path / "deny.json"
    save_allowlist(path, Allowlist(hotkeys={"5Bad"}, mode="deny"))
    monkeypatch.delenv("HONMONO_DT_ALLOWLIST", raising=False)
    monkeypatch.setenv("HONMONO_DT_ALLOWLIST_PATH", str(path))
    al = load_allowlist()
    assert al.permits("5Good")
    assert not al.permits("5Bad")


def test_empty_allow_blocks_all(tmp_path: Path, monkeypatch):
    path = tmp_path / "lock.json"
    save_allowlist(path, Allowlist(hotkeys=set(), mode="allow"))
    monkeypatch.delenv("HONMONO_DT_ALLOWLIST", raising=False)
    monkeypatch.setenv("HONMONO_DT_ALLOWLIST_PATH", str(path))
    al = load_allowlist()
    assert al.active
    assert al.mode == "allow"
    assert not al.permits("5Anyone")
    kept, blocked = al.filter_scores({"5A": 1.0, "5B": 0.5})
    assert kept == {}
    assert set(blocked) == {"5A", "5B"}


def test_api_outage_fail_closed(tmp_path: Path, monkeypatch):
    from honmono.dt.allowlist import resolve_allowlist

    monkeypatch.delenv("HONMONO_DT_ALLOWLIST", raising=False)
    monkeypatch.setenv("HONMONO_DT_ALLOWLIST_PATH", str(tmp_path / "missing.json"))
    monkeypatch.setenv("HONMONO_API_URL", "https://api.example.invalid")
    monkeypatch.setenv("HONMONO_BOOTSTRAP_TOKEN", "tok")
    monkeypatch.setenv("HONMONO_DT_ALLOWLIST_FAIL_CLOSED", "1")
    monkeypatch.setenv("HONMONO_DT_ALLOWLIST_SYNC", "1")

    def _fail(**_kwargs):
        return None

    monkeypatch.setattr("honmono.dt.allowlist.fetch_allowlist_from_api", _fail)
    al = resolve_allowlist()
    assert al.mode == "allow"
    assert al.hotkeys == set()
    assert al.source == "api-fail-closed"
    assert not al.permits("5Anyone")
