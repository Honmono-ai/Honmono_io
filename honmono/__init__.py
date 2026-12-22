"""Honmono: document forgery detection subnet for Bittensor."""

# ruff: noqa: E402
from honmono.core.dotenv import load_project_env

load_project_env()

from honmono.core.constants import MECHANISM_VERSION, RELEASE_VERSION

__version__ = RELEASE_VERSION

__all__ = ["MECHANISM_VERSION", "RELEASE_VERSION", "__version__"]
