"""Customer serving bridge helpers (distributed global θ)."""

from honmono.dt.serving_bridge import (
    build_global_serving_manifest,
    should_serve_global,
    write_global_serving,
)

__all__ = [
    "build_global_serving_manifest",
    "should_serve_global",
    "write_global_serving",
]
