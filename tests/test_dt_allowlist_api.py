"""Validator pulls admin allowlist from honmono-api."""

from __future__ import annotations

from pathlib import Path

from honmono.dt.allowlist import fetch_allowlist_from_api, resolve_allowlist


class _Resp:
    def __init__(self, code: int, payload: dict):
        self.status_code = code
        self._payload = payload
        self.text = str(payload)

    def json(self):
        return self._payload


def test_fetch_allowlist_from_api(monkeypatch, tmp_path: Path):
    cache = tmp_path / "dt_allowlist.json"
    monkeypatch.setenv("HONMONO_API_URL", "http://api.test")
    monkeypatch.setenv("HONMONO_BOOTSTRAP_TOKEN", "tok")
    monkeypatch.setenv("HONMONO_DT_ALLOWLIST_PATH", str(cache))
    monkeypatch.delenv("HONMONO_DT_ALLOWLIST", raising=False)

    calls: list[str] = []

    def fake_get(url, headers=None, timeout=None):
        calls.append(url)
        assert headers["Authorization"] == "Bearer tok"
        return _Resp(200, {"mode": "allow", "hotkeys": ["5Good"]})

    class _Httpx:
        get = staticmethod(fake_get)

    monkeypatch.setitem(__import__("sys").modules, "httpx", _Httpx)

    al = fetch_allowlist_from_api()
    assert al is not None
    assert al.permits("5Good")
    assert not al.permits("5Bad")
    assert cache.is_file()
    assert "allowlist/export" in calls[0]


def test_fetch_empty_allow_locks(monkeypatch, tmp_path: Path):
    cache = tmp_path / "lock.json"
    monkeypatch.setenv("HONMONO_API_URL", "http://api.test")
    monkeypatch.setenv("HONMONO_BOOTSTRAP_TOKEN", "tok")
    monkeypatch.setenv("HONMONO_DT_ALLOWLIST_PATH", str(cache))
    monkeypatch.delenv("HONMONO_DT_ALLOWLIST", raising=False)

    def fake_get(url, headers=None, timeout=None):
        return _Resp(200, {"mode": "allow", "hotkeys": []})

    class _Httpx:
        get = staticmethod(fake_get)

    monkeypatch.setitem(__import__("sys").modules, "httpx", _Httpx)
    al = fetch_allowlist_from_api()
    assert al is not None
    assert al.mode == "allow"
    assert al.active
    assert not al.permits("5Anyone")


def test_resolve_falls_back_to_file(monkeypatch, tmp_path: Path):
    from honmono.dt.allowlist import Allowlist, save_allowlist

    path = tmp_path / "al.json"
    save_allowlist(path, Allowlist(hotkeys={"5File"}, mode="allow"))
    monkeypatch.setenv("HONMONO_DT_ALLOWLIST_PATH", str(path))
    monkeypatch.delenv("HONMONO_API_URL", raising=False)
    monkeypatch.delenv("HONMONO_REPORT_URL", raising=False)
    monkeypatch.delenv("HONMONO_DT_ALLOWLIST", raising=False)

    al = resolve_allowlist()
    assert al.permits("5File")
    assert not al.permits("5Other")
