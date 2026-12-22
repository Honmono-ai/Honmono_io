"""C1: package checks run under rlimits in a child process."""

from __future__ import annotations

from pathlib import Path

import pytest

from honmono.core.isolated import scan_submission_isolated
from honmono.core.package import PackageError, scan_submission
from tests.helpers import make_image_package


def test_isolated_scan_matches_in_process(tmp_path: Path) -> None:
    root = make_image_package(tmp_path / "pkg")
    direct = scan_submission(root)
    isolated = scan_submission_isolated(root)
    assert isolated.digest == direct.digest
    assert set(isolated.lanes) == set(direct.lanes)


def test_isolated_scan_refuses_bad_package(tmp_path: Path) -> None:
    root = tmp_path / "empty"
    root.mkdir()
    with pytest.raises(PackageError, match="no scan"):
        scan_submission_isolated(root)
