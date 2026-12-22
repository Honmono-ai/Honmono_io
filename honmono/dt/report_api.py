"""Push DT window reports, relay signed consensus receipts, and pull published globals via honmono-api.

Hardened client behavior (D12 + Option 1):
- Reuses a pooled ``httpx.Client`` with keep-alive connections.
- Retries ``429`` (respecting ``Retry-After``) and ``5xx`` / transient transport errors
  with bounded exponential backoff + jitter so validator bursts never storm the API.
- Short client-side TTL cache on ``pull_dt_globals()`` so multi-lane loops share 1 GET.
"""

from __future__ import annotations

import logging
import os
import random
import threading
import time
from typing import Any

log = logging.getLogger("honmono.dt.report_api")

_HTTP_LOCK = threading.Lock()
_HTTP_CLIENT: Any = None
_GLOBALS_CACHE_LOCK = threading.Lock()
_GLOBALS_CACHE: tuple[float, str, dict[str, dict[str, Any]]] | None = None
_GLOBALS_CACHE_TTL = 2.0


def _http_client() -> Any:
    global _HTTP_CLIENT
    import httpx

    if not hasattr(httpx, "Client"):
        return None
    with _HTTP_LOCK:
        if _HTTP_CLIENT is None:
            _HTTP_CLIENT = httpx.Client(
                limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
                timeout=15.0,
            )
        return _HTTP_CLIENT


def _api_base() -> str | None:
    # Unified URL priority with allowlist.py (HONMONO_API_URL first, then HONMONO_REPORT_URL)
    # so receipts, reports, and allowlist never silently talk to two different servers.
    base = (
        os.environ.get("HONMONO_API_URL")
        or os.environ.get("HONMONO_REPORT_URL")
        or ""
    ).strip().rstrip("/")
    if not base:
        return None
    if base.endswith("/v1/admin/dt/round"):
        return base[: -len("/v1/admin/dt/round")]
    return base


def report_endpoint() -> str | None:
    base = _api_base()
    return f"{base}/v1/admin/dt/round" if base else None


def receipt_post_endpoint(*, has_token: bool = False) -> str | None:
    base = _api_base()
    if not base:
        return None
    # Issue 7: Any permitted validator can submit signed receipts publicly without an owner token.
    return f"{base}/v1/admin/dt/receipt" if has_token else f"{base}/v1/dt/receipt"


def receipt_list_endpoint(*, has_token: bool = False) -> str | None:
    base = _api_base()
    if not base:
        return None
    return f"{base}/v1/admin/dt/receipts" if has_token else f"{base}/v1/dt/receipts"


def pin_attestation_endpoint(*, has_token: bool = False) -> str | None:
    base = _api_base()
    if not base:
        return None
    return (
        f"{base}/v1/admin/dt/pin-attestation"
        if has_token
        else f"{base}/v1/dt/pin-attestation"
    )


def globals_endpoint() -> str | None:
    base = _api_base()
    return f"{base}/v1/dt/globals" if base else None


def clear_globals_cache() -> None:
    global _GLOBALS_CACHE
    with _GLOBALS_CACHE_LOCK:
        _GLOBALS_CACHE = None


def _request_with_retry(
    method: str,
    url: str,
    *,
    json: Any = None,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 10.0,
    max_attempts: int = 3,
    sleep_fn=time.sleep,
) -> Any:
    """Execute HTTP request with bounded retry on 429 / 5xx / transport errors."""
    client = _http_client()
    last_exc: Exception | None = None
    for attempt in range(max(1, int(max_attempts))):
        try:
            if client is not None:
                resp = client.request(
                    method,
                    url,
                    json=json,
                    params=params,
                    headers=headers,
                    timeout=timeout,
                )
            else:
                import httpx

                fn = getattr(httpx, method.lower())
                kw: dict[str, Any] = {"headers": headers, "timeout": timeout}
                if json is not None:
                    kw["json"] = json
                if params is not None:
                    kw["params"] = params
                resp = fn(url, **kw)
            if resp.status_code == 429 and attempt + 1 < max_attempts:
                retry_hdr = resp.headers.get("Retry-After") or resp.headers.get("retry-after")
                try:
                    wait = min(5.0, max(0.1, float(retry_hdr)))
                except (TypeError, ValueError):
                    wait = min(4.0, 0.5 * (2**attempt))
                sleep_fn(wait)
                continue
            if resp.status_code >= 500 and attempt + 1 < max_attempts:
                wait = min(4.0, 0.4 * (2**attempt) + random.uniform(0.0, 0.2))
                sleep_fn(wait)
                continue
            return resp
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt + 1 < max_attempts:
                wait = min(4.0, 0.4 * (2**attempt) + random.uniform(0.0, 0.2))
                sleep_fn(wait)
                continue
            raise
    if last_exc is not None:
        raise last_exc
    return None


def push_dt_round_report(report: dict[str, Any]) -> bool:
    """POST aggregate report to honmono-api (validator or bootstrap auth). Best-effort."""
    url = report_endpoint()
    from honmono.dt.allowlist import api_auth_token

    token = api_auth_token()
    if not url or not token:
        return False
    try:
        resp = _request_with_retry(
            "POST",
            url,
            json=report,
            headers={"Authorization": f"Bearer {token}"},
            timeout=15.0,
        )
        if resp is None or resp.status_code >= 400:
            code = getattr(resp, "status_code", "?")
            text = str(getattr(resp, "text", ""))[:200]
            log.warning("dt report push %s → %s %s", url, code, text)
            return False
        log.info("dt report pushed to %s", url)
        return True
    except Exception as exc:  # noqa: BLE001
        log.warning("dt report push failed: %s", exc)
        return False


def push_dt_receipt(
    lane: str,
    round_index: int,
    window: int,
    proposer: str,
    receipt_payload: dict[str, Any],
) -> bool:
    """Relay a signed validator MergeReceipt via honmono-api (permissionless with sr25519 permit; Issue 7)."""
    from honmono.dt.allowlist import api_auth_token

    token = api_auth_token()
    url = receipt_post_endpoint(has_token=bool(token))
    if not url:
        return False
    body = {
        "lane": str(lane),
        "round": int(round_index),
        "window": int(window),
        "proposer": str(proposer),
        "receipt": (
            receipt_payload.get("receipt")
            if isinstance(receipt_payload.get("receipt"), dict)
            else receipt_payload
        ),
    }
    headers = {"Authorization": f"Bearer {token}"} if token else None
    try:
        resp = _request_with_retry(
            "POST",
            url,
            json=body,
            headers=headers,
            timeout=10.0,
        )
        if resp is None or resp.status_code >= 400:
            code = getattr(resp, "status_code", "?")
            text = str(getattr(resp, "text", ""))[:200]
            log.warning("dt receipt push %s → %s %s", url, code, text)
            return False
        return True
    except Exception as exc:  # noqa: BLE001
        log.warning("dt receipt push failed: %s", exc)
        return False


def pull_dt_receipts(
    lane: str,
    round_index: int,
    *,
    window: int | None = None,
) -> list[dict[str, Any]]:
    """Fetch peer validator signed receipts from honmono-api (public read supported; Issue 7)."""
    from honmono.dt.allowlist import api_auth_token

    token = api_auth_token()
    url = receipt_list_endpoint(has_token=bool(token))
    if not url:
        return []
    params: dict[str, Any] = {"lane": str(lane), "round": int(round_index)}
    if window is not None:
        params["window"] = int(window)
    headers = {"Authorization": f"Bearer {token}"} if token else None
    try:
        resp = _request_with_retry(
            "GET",
            url,
            params=params,
            headers=headers,
            timeout=10.0,
        )
        if resp is None or resp.status_code >= 400:
            code = getattr(resp, "status_code", "?")
            log.warning("dt receipts pull %s → %s", url, code)
            return []
        data = resp.json()
        items = data.get("receipts") if isinstance(data, dict) else data
        return [x for x in (items or []) if isinstance(x, dict)]
    except Exception as exc:  # noqa: BLE001
        log.warning("dt receipts pull failed (%s): %s", url, exc)
        return []


def push_dt_pin_attestation(attestation: dict[str, Any]) -> bool:
    """Post a validator pin attestation verifying a published θ (tokenless sr25519 supported; Issue 7)."""
    from honmono.dt.allowlist import api_auth_token

    token = api_auth_token()
    url = pin_attestation_endpoint(has_token=bool(token))
    if not url:
        return False
    headers = {"Authorization": f"Bearer {token}"} if token else None
    try:
        resp = _request_with_retry(
            "POST",
            url,
            json=dict(attestation),
            headers=headers,
            timeout=10.0,
            max_attempts=2,
        )
        if resp is None or resp.status_code >= 400:
            return False
        clear_globals_cache()
        return True
    except Exception as exc:  # noqa: BLE001
        log.warning("dt pin attestation push failed: %s", exc)
        return False


def pull_dt_globals(*, use_cache: bool = True) -> dict[str, dict[str, Any]]:
    """Fetch latest Option 1 quorum-published globals from public ``GET /v1/dt/globals``."""
    global _GLOBALS_CACHE
    url = globals_endpoint()
    if not url:
        return {}
    now = time.monotonic()
    if use_cache:
        with _GLOBALS_CACHE_LOCK:
            if _GLOBALS_CACHE is not None:
                exp, cached_url, cached_val = _GLOBALS_CACHE
                if cached_url == url and now < exp:
                    return dict(cached_val)
    try:
        resp = _request_with_retry("GET", url, timeout=8.0, max_attempts=2)
        if resp is None or resp.status_code >= 400:
            return {}
        data = resp.json()
        raw = data.get("globals") if isinstance(data, dict) else None
        if not isinstance(raw, dict):
            return {}
        cleaned = {
            str(lane).strip().lower(): dict(info)
            for lane, info in raw.items()
            if isinstance(info, dict)
        }
        with _GLOBALS_CACHE_LOCK:
            _GLOBALS_CACHE = (time.monotonic() + _GLOBALS_CACHE_TTL, url, cleaned)
        return dict(cleaned)
    except Exception:  # noqa: BLE001
        return {}
