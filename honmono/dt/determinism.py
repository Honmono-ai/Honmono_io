"""Pin CPU scoring/merge determinism with configurable thread count (V8)."""

from __future__ import annotations

import contextlib


def pin_determinism(*, threads: int | None = None) -> None:
    """Deterministic CPU eval kernels with bounded threads (V8)."""
    try:
        import torch
    except ImportError:
        return
    if threads is None:
        from honmono.dt.constants import DT_EVAL_THREADS

        threads = int(DT_EVAL_THREADS)
    torch.set_num_threads(max(1, int(threads)))
    if hasattr(torch, "set_num_interop_threads"):
        with contextlib.suppress(RuntimeError):
            torch.set_num_interop_threads(1)
    with contextlib.suppress(Exception):
        torch.use_deterministic_algorithms(True, warn_only=True)
    backends = getattr(torch, "backends", None)
    cudnn = getattr(backends, "cudnn", None) if backends is not None else None
    if cudnn is not None:
        cudnn.deterministic = True
        cudnn.benchmark = False
