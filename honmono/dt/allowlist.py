"""Admin allowlist: who may participate in mining rewards / merge.

Modes:
- ``open`` — all hotkeys eligible
- ``allow`` — only listed hotkeys (empty list = nobody — lock the net)
- ``deny`` — all except listed hotkeys (empty list ≈ open)

Sources (merged, first file wins for path; env always applied):
- ``HONMONO_DT_ALLOWLIST`` comma-separated hotkeys
- ``HONMONO_DT_ALLOWLIST_PATH`` JSON file ``{"hotkeys":[...],"mode":"allow"|"deny"|"open"}``
- default ``{HONMONO_HOME}/dt_allowlist.json`` when present
- live API ``GET /v1/admin/allowlist/export`` (preferred)
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger("honmono.dt.allowlist")


@dataclass
class Allowlist:
    """``mode=allow``: only ``hotkeys`` may be paid. ``mode=deny``: all except listed."""

    hotkeys: set[str] = field(default_factory=set)
    mode: str = "allow"  # allow | deny | open
    source: str = ""

    @property
    def active(self) -> bool:
        # Empty allow is still active (blocks everyone). Empty deny is inert ≈ open.
        if self.mode == "allow":
            return True
        if self.mode == "deny":
            return bool(self.hotkeys)
        return False

    def permits(self, hotkey: str) -> bool:
        key = (hotkey or "").strip()
        if not key:
            return False
        if self.mode == "open" or not self.active:
            return True
        if self.mode == "deny":
            return key not in self.hotkeys
        return key in self.hotkeys

    def filter_scores(self, scores: dict[str, float]) -> tuple[dict[str, float], list[str]]:
        """Return (kept_scores, blocked_hotkeys)."""
        if not self.active:
            return dict(scores), []
        kept: dict[str, float] = {}
        blocked: list[str] = []
        for hk, score in scores.items():
            if self.permits(hk):
                kept[hk] = float(score)
            else:
                blocked.append(hk)
        return kept, blocked

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "hotkeys": sorted(self.hotkeys),
            "source": self.source,
            "active": self.active,
        }


def _default_path() -> Path | None:
    raw = (os.environ.get("HONMONO_DT_ALLOWLIST_PATH") or "").strip()
    if raw:
        return Path(raw).expanduser()
    home = (os.environ.get("HONMONO_HOME") or "").strip()
    if home:
        path = Path(home).expanduser() / "dt_allowlist.json"
        return path
    return None


def load_allowlist(path: Path | None = None) -> Allowlist:
    al = Allowlist(mode="open", source="default-open")
    file_path = path or _default_path()
    if file_path is not None and file_path.is_file():
        try:
            data = json.loads(file_path.read_text(encoding="utf-8"))
            mode = str(data.get("mode") or "allow").lower()
            keys = {str(x).strip() for x in (data.get("hotkeys") or []) if str(x).strip()}
            if mode == "open":
                al = Allowlist(mode="open", source=str(file_path))
            elif mode in {"allow", "deny"}:
                al = Allowlist(hotkeys=keys, mode=mode, source=str(file_path))
        except Exception as exc:  # noqa: BLE001
            log.warning("allowlist file unreadable %s: %s", file_path, exc)

    env_keys = (os.environ.get("HONMONO_DT_ALLOWLIST") or "").strip()
    if env_keys:
        keys = {k.strip() for k in env_keys.split(",") if k.strip()}
        env_mode = (os.environ.get("HONMONO_DT_ALLOWLIST_MODE") or "allow").strip().lower()
        if env_mode not in {"allow", "deny"}:
            env_mode = "allow"
        if keys:
            # Env overlays / replaces file hotkeys when set
            merged = set(al.hotkeys) | keys if al.active and al.mode == env_mode else keys
            al = Allowlist(hotkeys=merged, mode=env_mode, source=(al.source + "+env").strip("+"))
    return al


def save_allowlist(path: Path, allowlist: Allowlist) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "mode": allowlist.mode,
        "hotkeys": sorted(allowlist.hotkeys),
    }
    dest.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return dest


def api_auth_token() -> str:
    """Validator-scoped token first (D12); bootstrap only as owner-host fallback."""
    return (
        os.environ.get("HONMONO_VALIDATOR_TOKEN")
        or os.environ.get("HONMONO_BOOTSTRAP_TOKEN")
        or os.environ.get("HONMONO_API_BOOTSTRAP_TOKEN")
        or ""
    ).strip()


def fetch_allowlist_from_api(*, timeout: float = 10.0) -> Allowlist | None:
    """Pull admin allowlist from honmono-api (``GET /v1/admin/allowlist/export``).

    Env:
      ``HONMONO_API_URL`` / ``HONMONO_REPORT_URL`` — API base
      ``HONMONO_VALIDATOR_TOKEN`` / ``HONMONO_BOOTSTRAP_TOKEN`` — auth
      ``HONMONO_DT_ALLOWLIST_SYNC=0`` — disable remote pull
    On success, caches to ``HONMONO_DT_ALLOWLIST_PATH`` (or ``HONMONO_HOME/dt_allowlist.json``)
    so the next window still works if the API is briefly down.
    """
    if (os.environ.get("HONMONO_DT_ALLOWLIST_SYNC") or "1").strip().lower() in {
        "0",
        "false",
        "no",
        "off",
    }:
        return None
    base = (
        os.environ.get("HONMONO_API_URL")
        or os.environ.get("HONMONO_REPORT_URL")
        or ""
    ).strip().rstrip("/")
    token = api_auth_token()
    if not base or not token:
        return None
    url = base if base.endswith("/v1/admin/allowlist/export") else f"{base}/v1/admin/allowlist/export"
    try:
        from honmono.dt.report_api import _request_with_retry

        resp = _request_with_retry(
            "GET",
            url,
            headers={"Authorization": f"Bearer {token}"},
            timeout=timeout,
            max_attempts=3,
        )
        if resp is None or resp.status_code >= 400:
            code = getattr(resp, "status_code", "?")
            text = str(getattr(resp, "text", ""))[:200]
            log.warning("allowlist fetch %s → %s %s", url, code, text)
            return None
        data = resp.json()
        if not isinstance(data, dict):
            log.warning("allowlist fetch non-object payload")
            return None
        # F9: NEVER default a missing mode field to "open" — fail closed / keep cached list.
        raw_mode = data.get("mode")
        mode = str(raw_mode).strip().lower() if isinstance(raw_mode, str) else ""
        keys = {str(x).strip() for x in (data.get("hotkeys") or []) if str(x).strip()}
        if mode == "open":
            al = Allowlist(mode="open", source=f"api:{url}")
        elif mode in {"allow", "deny"}:
            # Empty allow is intentional lock; empty deny ≈ open (no denials).
            al = Allowlist(hotkeys=keys, mode=mode, source=f"api:{url}")
        else:
            log.warning("allowlist fetch missing/unknown mode %r — refusing fail-open (F9)", raw_mode)
            return None
        cache = _default_path()
        if cache is not None:
            try:
                save_allowlist(cache, al)
            except Exception as exc:  # noqa: BLE001
                log.warning("allowlist cache write failed: %s", exc)
        log.info("allowlist synced from API mode=%s keys=%s active=%s", al.mode, len(al.hotkeys), al.active)
        return al
    except Exception as exc:  # noqa: BLE001
        log.warning("allowlist fetch failed: %s", exc)
        return None


def _api_configured() -> bool:
    base = (
        os.environ.get("HONMONO_API_URL")
        or os.environ.get("HONMONO_REPORT_URL")
        or ""
    ).strip()
    token = api_auth_token()
    sync_off = (os.environ.get("HONMONO_DT_ALLOWLIST_SYNC") or "1").strip().lower() in {
        "0",
        "false",
        "no",
        "off",
    }
    return bool(base and token and not sync_off)


def _fail_closed_enabled() -> bool:
    from honmono.dt.constants import DT_ALLOWLIST_FAIL_CLOSED

    return str(DT_ALLOWLIST_FAIL_CLOSED).strip().lower() in {"1", "true", "yes", "on"}


def resolve_allowlist(path: Path | None = None) -> Allowlist:
    """Prefer live API allowlist; fall back to file/env.

    When the API is configured but unreachable and there is no disk cache,
    fail **closed** (mode=allow, empty hotkeys) so an outage cannot open the
    gate. Disable with ``HONMONO_DT_ALLOWLIST_FAIL_CLOSED=0``.
    """
    remote = fetch_allowlist_from_api()
    if remote is not None:
        return remote
    cached = load_allowlist(path)
    if _api_configured() and cached.source == "default-open" and _fail_closed_enabled():
        log.warning("allowlist API unavailable and no cache — fail-closed lock")
        return Allowlist(mode="allow", hotkeys=set(), source="api-fail-closed")
    return cached
