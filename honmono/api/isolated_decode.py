"""Decode uploads in a memory-capped child process (N5).

A tiny PDF with an absurd MediaBox must not allocate gigabytes inside the
API worker. The child applies the same rlimits as package checks, then
returns a PNG + structure vector over a pipe.
"""

from __future__ import annotations

import contextlib
import io
import multiprocessing as mp
import os
import resource
import threading
from typing import Any

import numpy as np
from PIL import Image

from honmono.api.decode import Reject, read_page
from honmono.core.constants import PACKAGE_CHECK_MEMORY_BYTES, PACKAGE_CHECK_TIMEOUT_SECONDS
from honmono.core.lanes import Lane

# Decoding a page should stay well under the package-check budget.
DECODE_MEMORY_BYTES = min(PACKAGE_CHECK_MEMORY_BYTES, 512 * 1024 * 1024)
DECODE_TIMEOUT_SECONDS = min(PACKAGE_CHECK_TIMEOUT_SECONDS, 30.0)
_DECODE_SLOTS = threading.BoundedSemaphore(max(1, int(os.environ.get("HONMONO_DECODE_WORKERS", "4"))))


def _apply_rlimits(memory_bytes: int) -> None:
    for name in ("RLIMIT_AS", "RLIMIT_DATA", "RLIMIT_RSS"):
        limit = getattr(resource, name, None)
        if limit is None:
            continue
        try:
            soft, hard = resource.getrlimit(limit)
            capped = memory_bytes if hard < 0 else min(memory_bytes, hard)
            resource.setrlimit(limit, (capped, hard if hard > 0 else capped))
        except (ValueError, OSError):
            continue


def _worker(data: bytes, lane: str, memory_bytes: int, conn: mp.connection.Connection) -> None:
    try:
        _apply_rlimits(memory_bytes)
        image, vector = read_page(data, Lane.parse(lane))
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        conn.send({"ok": True, "png": buf.getvalue(), "structure": vector.astype(np.float32).tolist()})
    except Reject as exc:
        conn.send({"ok": False, "error": str(exc), "kind": "Reject"})
    except Exception as exc:  # noqa: BLE001 - surface OOM / bombs as rejects
        conn.send({"ok": False, "error": f"{type(exc).__name__}: {exc}", "kind": "crash"})
    finally:
        with contextlib.suppress(OSError):
            conn.close()


def read_page_isolated(
    data: bytes,
    lane: Lane,
    *,
    memory_bytes: int = DECODE_MEMORY_BYTES,
    timeout: float = DECODE_TIMEOUT_SECONDS,
) -> tuple[Image.Image, np.ndarray]:
    """Same as ``read_page``, but the heavy raster runs under an address-space cap."""
    # Tiny images: skip the process spawn cost.
    if len(data) < 64 * 1024 and not data.startswith(b"%PDF-"):
        return read_page(data, lane)

    if not _DECODE_SLOTS.acquire(timeout=timeout):
        raise Reject("decode queue is full")
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe(duplex=False)
    proc = ctx.Process(
        target=_worker,
        args=(data, lane.value, memory_bytes, child),
        daemon=True,
    )
    proc.start()
    child.close()
    try:
        if parent.poll(timeout):
            payload: dict[str, Any] = parent.recv()
        else:
            proc.terminate()
            proc.join(2)
            raise Reject("page decode timed out under the memory cap (N5)")
    finally:
        with contextlib.suppress(OSError):
            parent.close()
        if proc.is_alive():
            proc.terminate()
        proc.join(2)
        _DECODE_SLOTS.release()

    if not payload.get("ok"):
        kind = payload.get("kind")
        error = str(payload.get("error") or "decode failed")
        if kind == "Reject":
            raise Reject(error)
        raise Reject(error)
    with Image.open(io.BytesIO(payload["png"])) as opened:
        opened.load()
        image = opened.convert("RGB")
    vector = np.asarray(payload["structure"], dtype=np.float32)
    return image, vector
