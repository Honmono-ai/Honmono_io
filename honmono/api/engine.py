"""One warm detector process per lane.

Serving runs miner packages inside the same Docker sandbox validators use
(M3), unless ``HONMONO_API_SANDBOX=local`` (starter / offline probe only).
When ``HONMONO_API_LANE_DIGEST_<LANE>`` is set, the loaded package must match.
"""

from __future__ import annotations

import logging
import os
import shutil
import threading
from pathlib import Path

import numpy as np

from honmono.api.isolated_decode import read_page_isolated
from honmono.core.constants import SANDBOX_IMAGE, THRESHOLD
from honmono.core.lanes import Lane, spec_for
from honmono.core.package import ModelConfig, PackageError, scan_lane
from honmono.media.preprocess import shape_picture
from honmono.miner.package import STARTER_ROOT
from honmono.sandbox.runner import (
    ITEM_TIMEOUT_FACTOR,
    MIN_ITEM_TIMEOUT_SECONDS,
    DockerLauncher,
    Launcher,
    LocalLauncher,
    ModelProcess,
    RunError,
    _grid,
    _result,
)

log = logging.getLogger("honmono.api")


class Unavailable(RuntimeError):
    """No package is configured, or the worker did not stay up."""


def _launcher_for(package_dir: Path) -> Launcher:
    mode = os.environ.get("HONMONO_API_SANDBOX", "docker").strip().lower()
    if mode in ("local", "none", "off"):
        return LocalLauncher()
    if shutil.which("docker") is None:
        # Fail closed: never run untrusted miner code unsandboxed by accident (N8).
        raise Unavailable(
            "docker is not on PATH; refusing to serve miner code unsandboxed. "
            "Set HONMONO_API_SANDBOX=local only for the starter / offline probe."
        )
    image = os.environ.get("HONMONO_SANDBOX_IMAGE", "").strip() or SANDBOX_IMAGE
    return DockerLauncher(image)


def _expected_digest(lane: Lane) -> str:
    env = os.environ.get(f"HONMONO_API_LANE_DIGEST_{lane.value.upper()}", "").strip()
    if env:
        return env.lower()
    return os.environ.get("HONMONO_API_LANE_DIGEST", "").strip().lower()


class Engine:
    def __init__(self, root: Path | None = None) -> None:
        self.root = root
        self._lanes: dict[Lane, _Lane] = {}
        self._guard = threading.Lock()

    def close(self) -> None:
        with self._guard:
            lanes = list(self._lanes.values())
            self._lanes.clear()
        for lane in lanes:
            lane.close()

    def configured(self) -> dict[str, bool]:
        return {lane.value: self._folder(lane) is not None for lane in Lane}

    def detect(self, data: bytes, lane: Lane) -> dict[str, object]:
        folder = self._folder(lane)
        if folder is None:
            raise Unavailable(f"no detector is configured for {lane.value}")
        # Keep Reject as Reject so the API returns 400 (bad upload), not 503.
        image, structure = read_page_isolated(data, lane)
        worker = self._worker(lane, folder)
        arrays = {
            "inputs": shape_picture(image, worker.prep),
            "structure": np.asarray(structure, dtype=np.float32),
        }
        meta = {"width": image.width, "height": image.height}
        result = worker.predict(arrays, meta)
        if result.p_fake is None:
            raise Unavailable("the detector did not answer")
        edited = None if result.mask is None else round(float(result.mask.mean()), 4)
        return {
            "lane": lane.value,
            "p_fake": round(float(result.p_fake), 6),
            "forged": bool(result.p_fake >= THRESHOLD),
            "threshold": THRESHOLD,
            "source": result.source,
            "edited_share": edited,
            "width": image.width,
            "height": image.height,
            "seconds": round(float(result.seconds or 0.0), 3),
        }

    def _folder(self, lane: Lane) -> Path | None:
        if self.root is not None:
            folder = self.root / lane.value
        else:
            folder = STARTER_ROOT / lane.value / "package"
            if not (folder / "model.safetensors").is_file():
                return None
        if (folder / "model.py").is_file() and (folder / "model_config.yaml").is_file():
            return folder
        return None

    def _worker(self, lane: Lane, folder: Path) -> _Lane:
        with self._guard:
            worker = self._lanes.get(lane)
            if worker is None or worker.folder != folder:
                if worker is not None:
                    worker.close()
                worker = _Lane(folder, lane)
                self._lanes[lane] = worker
            return worker


class _Lane:
    def __init__(self, folder: Path, lane: Lane) -> None:
        self.folder = folder
        self.lane = lane
        self.lock = threading.Lock()
        self.proc: ModelProcess | None = None
        try:
            self.prep = ModelConfig.load(folder / "model_config.yaml", lane).preprocessing
        except PackageError as exc:
            raise Unavailable(str(exc)) from exc
        self._check_digest(folder, lane)
        limit_ms = spec_for(lane).speed_limit_ms
        self.timeout = max(MIN_ITEM_TIMEOUT_SECONDS, ITEM_TIMEOUT_FACTOR * limit_ms / 1000)
        self.launcher = _launcher_for(folder)

    @staticmethod
    def _check_digest(folder: Path, lane: Lane) -> None:
        expected = _expected_digest(lane)
        mode = os.environ.get("HONMONO_API_SANDBOX", "docker").strip().lower()
        # Docker serving must pin a digest so workers cannot drift off the ranked package (M3).
        if not expected and mode not in ("local", "none", "off"):
            raise Unavailable(
                f"set HONMONO_API_LANE_DIGEST_{lane.value.upper()} (or HONMONO_API_LANE_DIGEST) "
                "to the ranked lane_digest before serving in docker"
            )
        if not expected:
            return
        digest = ""
        try:
            digest = scan_lane(folder.parent, lane, check_code=False).digest.lower()
        except PackageError:
            from honmono.core.hashing import sha256_file, tree_digest

            files = {
                f"{lane.value}/{path.relative_to(folder).as_posix()}": (
                    sha256_file(path), path.stat().st_size)
                for path in folder.rglob("*") if path.is_file()
            }
            digest = tree_digest(files).lower()
        # Accept only the full digest or its first 32 hex chars exactly; a
        # prefix match let a shorter configured value pass too loosely (N8).
        short = digest[:32]
        if expected not in (digest, short):
            raise Unavailable(
                f"package digest {digest[:12]}… does not match configured {expected[:12]}…"
            )

    def close(self) -> None:
        with self.lock:
            self._drop()

    def predict(self, arrays: dict[str, np.ndarray], meta: dict[str, object]):
        with self.lock:
            self._ensure()
            assert self.proc is not None
            try:
                header, blobs, seconds = self.proc.predict("page", arrays, meta, self.timeout)
            except (RunError, TimeoutError, OSError) as exc:
                log.warning("detector %s failed: %s", self.lane.value, exc)
                self._drop()
                raise Unavailable("the detector did not answer") from exc
            layout = getattr(self.prep, "layout", "nchw")
            grid = _grid(arrays, self.lane, layout)
            result = _result("page", header, blobs, seconds, self.lane, grid, meta)
            if result.error:
                log.warning("detector %s rejected the page: %s", self.lane.value, result.error)
            return result

    def _ensure(self) -> None:
        if self.proc is not None and self.proc.proc.poll() is None:
            return
        self._drop()
        process = ModelProcess(self.launcher, self.folder, self.lane)
        try:
            process.start()
        except (RunError, TimeoutError, OSError) as exc:
            process.close()
            log.warning("detector %s did not load: %s", self.lane.value, exc)
            raise Unavailable("the detector failed to load") from exc
        self.proc = process

    def _drop(self) -> None:
        if self.proc is not None:
            self.proc.close()
            self.proc = None


def root_from_env() -> Path | None:
    raw = os.environ.get("HONMONO_API_ROOT", "").strip()
    return Path(raw) if raw else None
