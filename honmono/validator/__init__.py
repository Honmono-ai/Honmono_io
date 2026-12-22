"""Hardened Docker image runner for the Honmono DT validator.

The validator is distributed as a compiled, shell-less Docker image
(``bateesa/validatot:latest`` / ``bateesa/validatot:gpu``).
"""

from __future__ import annotations

from honmono.validator.docker_runner import (
    DEFAULT_CONTAINER_NAME,
    DEFAULT_CPU_IMAGE,
    DEFAULT_GPU_IMAGE,
    ValidatorImageConfig,
    build_doctor_command,
    build_run_command,
    run_validator_container,
)

__all__ = [
    "DEFAULT_CONTAINER_NAME",
    "DEFAULT_CPU_IMAGE",
    "DEFAULT_GPU_IMAGE",
    "ValidatorImageConfig",
    "build_doctor_command",
    "build_run_command",
    "run_validator_container",
]
