"""Run package checks in a child process with rlimits (C1).

YAML parse, safetensors header reads and AST policy checks happen here so a
poisoned package cannot exhaust the validator's own address space or CPU.
"""

from __future__ import annotations

import contextlib
import json
import multiprocessing as mp
import resource
import sys
from pathlib import Path

from honmono.core.constants import (
    PACKAGE_CHECK_CPU_SECONDS,
    PACKAGE_CHECK_MEMORY_BYTES,
    PACKAGE_CHECK_TIMEOUT_SECONDS,
)
from honmono.core.package import PackageError, Submission, scan_submission


def _apply_rlimits(*, cpu_seconds: int, memory_bytes: int) -> None:
    with contextlib.suppress(ValueError, OSError):
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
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
    with contextlib.suppress(ValueError, OSError):
        resource.setrlimit(resource.RLIMIT_FSIZE, (memory_bytes, memory_bytes))


def _worker(
    root: str,
    check_code: bool,
    cpu_seconds: int,
    memory_bytes: int,
    conn: mp.connection.Connection,
) -> None:
    try:
        _apply_rlimits(cpu_seconds=cpu_seconds, memory_bytes=memory_bytes)
        submission = scan_submission(root, check_code=check_code)
        conn.send({"ok": True, "digest": submission.digest})
    except PackageError as exc:
        conn.send({"ok": False, "error": str(exc), "kind": "PackageError"})
    except Exception as exc:  # noqa: BLE001 - surface any bomb as a refused package
        conn.send({"ok": False, "error": f"{type(exc).__name__}: {exc}", "kind": "crash"})
    finally:
        with contextlib.suppress(OSError):
            conn.close()


def scan_submission_isolated(
    root: str | Path,
    *,
    check_code: bool = True,
    cpu_seconds: int = PACKAGE_CHECK_CPU_SECONDS,
    memory_bytes: int = PACKAGE_CHECK_MEMORY_BYTES,
    timeout: float = PACKAGE_CHECK_TIMEOUT_SECONDS,
) -> Submission:
    """Validate ``root`` in a rlimited child, then re-load it in-process without re-checking code.

    The child does the expensive / memory-risky work (YAML, AST, safetensors headers).
    The parent rebuilds the ``Submission`` with ``check_code=False`` once the child succeeds.
    """
    root = Path(root)
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe(duplex=False)
    proc = ctx.Process(
        target=_worker,
        args=(str(root), check_code, cpu_seconds, memory_bytes, child),
        daemon=True,
    )
    proc.start()
    child.close()
    payload: object | None = None
    try:
        if not parent.poll(timeout):
            proc.kill()
            proc.join(5)
            raise PackageError(f"package check timed out after {timeout:.0f}s")
        payload = parent.recv()
    except EOFError as exc:
        proc.kill()
        proc.join(5)
        raise PackageError("package check subprocess died without a result") from exc
    finally:
        parent.close()
        if proc.is_alive():
            proc.join(5)
        if proc.is_alive():
            proc.kill()
            proc.join(5)

    if not isinstance(payload, dict):
        raise PackageError(f"package check aborted (exit {proc.exitcode})")
    if not payload.get("ok"):
        raise PackageError(str(payload.get("error") or "package check failed"))

    # Safe to re-scan in-process: code policy already passed in the child.
    submission = scan_submission(root, check_code=False)
    if submission.digest != payload["digest"]:
        raise PackageError("package digest changed between isolated check and reload")
    return submission


def _main() -> int:
    """CLI helper for debugging: python -m honmono.core.isolated <path>."""
    if len(sys.argv) < 2:
        print("usage: python -m honmono.core.isolated <package-root>", file=sys.stderr)
        return 2
    try:
        submission = scan_submission_isolated(sys.argv[1])
    except PackageError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 1
    print(json.dumps({
        "ok": True,
        "digest": submission.digest,
        "lanes": [lane.value for lane in submission.lanes],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
