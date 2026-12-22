"""Load a local ``.env`` into ``os.environ`` without overriding existing keys."""

from __future__ import annotations

import os
from pathlib import Path


def load_project_env(path: str | Path | None = None) -> Path | None:
    """Read ``HONMONO_ENV_FILE`` or ``./.env`` so README commands see operator config.

    Existing process environment always wins. Missing files are ignored.
    Set ``HONMONO_SKIP_DOTENV=1`` to disable auto-load (tests).
    """
    skip = (os.environ.get("HONMONO_SKIP_DOTENV") or "").strip().lower()
    explicit = (os.environ.get("HONMONO_ENV_FILE") or "").strip()
    if path is not None:
        candidate = Path(path)
    elif skip in {"1", "true", "yes", "on"}:
        return None
    elif explicit:
        candidate = Path(explicit).expanduser()
    else:
        candidate = Path.cwd() / ".env"
    if not candidate.is_file():
        return None
    for raw in candidate.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export ") :].strip()
        if not key or key in os.environ:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ[key] = value
    return candidate
