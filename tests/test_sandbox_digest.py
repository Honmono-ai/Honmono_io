"""H3: DockerLauncher pins SANDBOX_IMAGE_DIGEST when set."""

from __future__ import annotations

from pathlib import Path

import pytest

from honmono.core.lanes import Lane
from honmono.sandbox.runner import DockerLauncher, RunError


def test_digest_pin_rewrites_tag_ref(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr("honmono.sandbox.runner.SANDBOX_IMAGE_DIGEST", "abc" * 21 + "abcd")
    monkeypatch.setattr("honmono.sandbox.runner.shutil.which", lambda _: "/usr/bin/docker")
    cmd = DockerLauncher("ghcr.io/honmono-ai/sandbox:1").command(tmp_path, Lane.SCAN, "t")
    assert "ghcr.io/honmono-ai/sandbox@sha256:" + ("abc" * 21 + "abcd") in cmd


def test_digest_pin_rejects_mismatched_digest_ref(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        "honmono.sandbox.runner.SANDBOX_IMAGE_DIGEST",
        "sha256:" + ("0" * 64),
    )
    monkeypatch.setattr("honmono.sandbox.runner.shutil.which", lambda _: "/usr/bin/docker")
    launcher = DockerLauncher("ghcr.io/honmono-ai/sandbox@sha256:" + ("1" * 64))
    with pytest.raises(RunError, match="does not match pinned"):
        launcher.command(tmp_path, Lane.SCAN, "t")
