"""The validator side of a model run: start the process, feed items, time answers.

``DockerLauncher`` is what validators use: no network, read only package and
root filesystem, every capability dropped, an unprivileged user, process and
memory limits. ``LocalLauncher`` runs the same worker as a plain subprocess,
for a miner scoring their own model; it is not a sandbox.

Timing is taken here, around each request and reply, so the model process
cannot influence it. Items go one at a time (batch of one), which is also
the latency a phone call or meeting plugin needs.
"""

from __future__ import annotations

import logging
import queue
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Protocol

import numpy as np

from honmono.core.constants import (
    MAX_FAILURE_SHARE,
    SANDBOX_IMAGE_DIGEST,
    SANDBOX_RESTART_EVERY,
    SPEED_PENALTY_MULTIPLE,
)
from honmono.core.constants import WARMUP_BUDGET_SECONDS as CONST_WARMUP
from honmono.core.lanes import Lane, spec_for
from honmono.core.outputs import OutputError, validate
from honmono.sandbox.protocol import read_frame, write_frame
from honmono.scoring.lane import ItemResult

log = logging.getLogger("honmono.sandbox")
LOAD_TIMEOUT_SECONDS: Final[float] = 180.0
MIN_ITEM_TIMEOUT_SECONDS: Final[float] = 10.0
ITEM_TIMEOUT_FACTOR: Final[float] = 20.0
SLOW_SHARE: Final[float] = 0.05
MAX_STDERR_BYTES: Final[int] = 256 * 1024
MAX_FRAME_QUEUE: Final[int] = 4
WRITE_TIMEOUT_SECONDS: Final[float] = 30.0
# Hard wall-clock budget for one model: load + warmup + items + slack (C1).
WARMUP_BUDGET_SECONDS: Final[float] = CONST_WARMUP
MODEL_WALL_SLACK_SECONDS: Final[float] = 60.0
# Hard sandbox defaults — not overridable via env (H2 / C1).
SANDBOX_CPUS: Final[str] = "1"
SANDBOX_MEMORY: Final[str] = "8g"
SANDBOX_MEMORY_SWAP: Final[str] = "8g"

Loader = Callable[[], tuple[dict[str, np.ndarray], dict[str, Any]]]


class RunError(RuntimeError):
    pass


class Launcher(Protocol):
    def command(self, package_dir: Path, lane: Lane, name: str) -> list[str]: ...

    def kill(self, name: str) -> None: ...


@dataclass(frozen=True, slots=True)
class LocalLauncher:
    """Plain subprocess. Fine for your own model; never for someone else's."""

    guard: bool = True

    def command(self, package_dir: Path, lane: Lane, name: str) -> list[str]:
        command = [
            sys.executable,
            "-c",
            "import sys; from honmono.sandbox.worker import main; raise SystemExit(main(sys.argv[1:]))",
            "--package",
            str(package_dir),
            "--lane",
            lane.value,
        ]
        return command if self.guard else [*command, "--no-guard"]

    def kill(self, name: str) -> None:
        return None


@dataclass(frozen=True, slots=True)
class DockerLauncher:
    image: str
    gpu: str | None = None  # CPU. A GPU index is accepted only when a caller sets one.
    memory: str = SANDBOX_MEMORY
    cpus: str = SANDBOX_CPUS
    pids: int = 512
    tmpfs: str = "/tmp:rw,size=2g"

    def command(self, package_dir: Path, lane: Lane, name: str) -> list[str]:
        if shutil.which("docker") is None:
            raise RunError("docker is not on PATH")
        image = self.image
        if SANDBOX_IMAGE_DIGEST:
            digest = SANDBOX_IMAGE_DIGEST if SANDBOX_IMAGE_DIGEST.startswith("sha256:") \
                else f"sha256:{SANDBOX_IMAGE_DIGEST}"
            if "@sha256:" in image:
                if not image.endswith(digest) and digest not in image:
                    raise RunError(f"sandbox image {image} does not match pinned {digest}")
            else:
                # Rewrite tag refs to digest so every validator pulls the same bytes (H3).
                base = image.split("@", 1)[0].rsplit(":", 1)[0]
                image = f"{base}@{digest}"
        # cpus/memory are constants — env overrides are ignored so validators agree (H2).
        command = [
            "docker", "run", "--rm", "-i", "--name", name,
            "--network", "none",
            "--log-driver", "none",
            "--read-only", "--tmpfs", self.tmpfs,
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--pids-limit", str(self.pids),
            "--memory", SANDBOX_MEMORY,
            "--memory-swap", SANDBOX_MEMORY_SWAP,
            "--cpus", SANDBOX_CPUS,
            "--cpuset-cpus", "0",
            "--user", "10001:10001",
            "-e", "HOME=/tmp", "-e", "HF_HUB_OFFLINE=1",
            "-e", "CUDA_VISIBLE_DEVICES=",
            "-e", "OMP_NUM_THREADS=1", "-e", "MKL_NUM_THREADS=1",
            "-e", "OPENBLAS_NUM_THREADS=1", "-e", "NUMEXPR_NUM_THREADS=1",
            "-v", f"{package_dir.resolve()}:/package:ro",
        ]
        if self.gpu is not None:
            command += ["--gpus", "all" if self.gpu == "all" else f"device={self.gpu}"]
        return [*command, image, "python", "-m", "honmono.sandbox.worker",
                "--package", "/package", "--lane", lane.value]

    def kill(self, name: str) -> None:
        subprocess.run(["docker", "kill", name], capture_output=True, check=False)


class ModelProcess:
    def __init__(self, launcher: Launcher, package_dir: Path, lane: Lane) -> None:
        self.launcher = launcher
        self.lane = lane
        self.name = f"honmono-{uuid.uuid4().hex[:12]}"
        command = launcher.command(package_dir, lane, self.name)
        self.proc = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        self._frames: queue.Queue[Any] = queue.Queue(maxsize=MAX_FRAME_QUEUE)
        self._stderr = bytearray()
        self._stderr_lock = threading.Lock()
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._drain, daemon=True).start()
        self.ready: dict[str, Any] = {}

    def _read(self) -> None:
        assert self.proc.stdout is not None
        while True:
            try:
                frame = read_frame(self.proc.stdout)
            except Exception as exc:  # noqa: BLE001 - EOF or garbage ends the stream
                self._frames.put(exc)
                return
            try:
                self._frames.put(frame, timeout=WRITE_TIMEOUT_SECONDS)
            except queue.Full:
                self._frames.put(RunError("unsolicited model output flooded the reader"))
                self.launcher.kill(self.name)
                return

    def _drain(self) -> None:
        assert self.proc.stderr is not None
        while True:
            chunk = self.proc.stderr.read(4096)
            if not chunk:
                return
            with self._stderr_lock:
                room = MAX_STDERR_BYTES - len(self._stderr)
                if room <= 0:
                    continue
                self._stderr.extend(chunk[:room])

    def logs(self) -> str:
        with self._stderr_lock:
            return bytes(self._stderr[-8000:]).decode("utf-8", errors="replace")

    def _next(self, timeout: float) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        try:
            frame = self._frames.get(timeout=timeout)
        except queue.Empty as exc:
            self.launcher.kill(self.name)
            raise TimeoutError(f"no answer within {timeout:.0f} s") from exc
        if isinstance(frame, Exception):
            raise RunError(f"model process ended: {frame}; logs: {self.logs()[-1500:]}")
        return frame

    def _write(self, header: dict[str, Any], arrays: dict[str, np.ndarray] | None = None) -> None:
        assert self.proc.stdin is not None
        error: list[BaseException] = []

        def _send() -> None:
            try:
                write_frame(self.proc.stdin, header, arrays)
            except BaseException as exc:  # noqa: BLE001
                error.append(exc)

        thread = threading.Thread(target=_send, daemon=True)
        thread.start()
        thread.join(timeout=WRITE_TIMEOUT_SECONDS)
        if thread.is_alive():
            self.launcher.kill(self.name)
            raise TimeoutError(f"stdin write blocked for {WRITE_TIMEOUT_SECONDS:.0f} s")
        if error:
            raise RunError(f"stdin write failed: {error[0]}")

    def start(self, timeout: float = LOAD_TIMEOUT_SECONDS) -> dict[str, Any]:
        header, _ = self._next(timeout)
        if header.get("type") != "ready":
            raise RunError(str(header.get("error") or "the model did not load"))
        self.ready = header
        return header

    def predict(
        self, item_id: str, arrays: Mapping[str, np.ndarray], meta: Mapping[str, Any],
        timeout: float,
    ) -> tuple[dict[str, Any], dict[str, np.ndarray], float]:
        started = time.perf_counter()
        self._write({"type": "predict", "id": item_id, "meta": dict(meta)}, dict(arrays))
        header, blobs = self._next(timeout)
        seconds = time.perf_counter() - started
        if header.get("id") != item_id:
            raise RunError(f"answer for {header.get('id')!r} arrived for item {item_id!r}")
        return header, blobs, seconds

    def close(self) -> None:
        try:
            if self.proc.poll() is None and self.proc.stdin is not None:
                write_frame(self.proc.stdin, {"type": "stop"})
                self.proc.stdin.close()
                self.proc.wait(timeout=20)
        except Exception:  # noqa: BLE001
            pass
        if self.proc.poll() is None:
            self.launcher.kill(self.name)
            self.proc.kill()


@dataclass(slots=True)
class RunOutcome:
    results: dict[str, ItemResult] = field(default_factory=dict)
    load_seconds: float = 0.0
    interface: str = ""
    error: str = ""
    stopped_early: str = ""


def _grid(arrays: Mapping[str, np.ndarray], lane: Lane, layout: str) -> tuple[int, int] | None:
    Lane.parse(lane)
    shape = arrays["inputs"].shape
    return (shape[-2], shape[-1]) if layout == "nchw" else (shape[-3], shape[-2])


def run_model(
    launcher: Launcher,
    package_dir: Path,
    lane: Lane,
    items: Iterable[tuple[str, Loader]],
    *,
    total: int,
    layout: str = "nchw",
    speed_factor: float = 1.0,
    item_timeout: float | None = None,
    warmup: Loader | None = None,
    restart_every: int = SANDBOX_RESTART_EVERY,
) -> RunOutcome:
    """Run every item through one model and collect validated results.

    Stops early only when the zero is already certain for the whole set:
    more failures than 1% of ``total``, or more items over the speed limit
    than 5% of ``total`` (which puts the p95 over the limit). The remaining
    items are recorded as not run.

    The process is restarted every ``restart_every`` pages so a model cannot
    hold the whole exam in memory and diff pairs (H1). Warm-up uses a
    synthetic page when ``warmup`` is set, never a scored exam item.
    """
    limit_ms = spec_for(lane).speed_limit_ms
    timeout = item_timeout or max(MIN_ITEM_TIMEOUT_SECONDS, ITEM_TIMEOUT_FACTOR * limit_ms / 1000)
    outcome = RunOutcome()
    failures = slow = 0
    pending = list(items)
    # Restarts are for sandboxed (Docker) runs only — local miner checks stay one process.
    use_restart = restart_every > 0 and not isinstance(launcher, LocalLauncher)
    effective_restart = restart_every if use_restart else 0
    n_restarts = 1 + (max(0, len(pending) - 1) // max(1, effective_restart or len(pending) or 1))
    if not use_restart:
        n_restarts = 1
    wall = (n_restarts * (LOAD_TIMEOUT_SECONDS + WARMUP_BUDGET_SECONDS)
            + timeout * max(total, len(pending)) + MODEL_WALL_SLACK_SECONDS)
    deadline = time.monotonic() + wall
    killed = threading.Event()
    process: ModelProcess | None = None

    def _watchdog() -> None:
        remaining = deadline - time.monotonic()
        if remaining > 0 and not killed.wait(timeout=remaining):
            log.warning("wall-clock budget %.0fs exceeded; killing model", wall)
            if process is not None:
                process.launcher.kill(process.name)
            killed.set()

    def _boot() -> ModelProcess:
        proc = ModelProcess(launcher, package_dir, lane)
        ready = proc.start()
        if not outcome.interface:
            outcome.load_seconds = float(ready.get("load_seconds") or 0.0)
            outcome.interface = str(ready.get("interface") or "")
        arrays, meta = (warmup or pending[0][1])()
        proc.predict("warmup", arrays, meta, timeout=max(timeout, WARMUP_BUDGET_SECONDS))
        return proc

    watcher = threading.Thread(target=_watchdog, daemon=True)
    watcher.start()
    try:
        try:
            process = _boot()
        except (RunError, TimeoutError) as exc:
            outcome.error = f"load: {exc}"
            return outcome

        for index, (item_id, loader) in enumerate(pending):
            if killed.is_set() or time.monotonic() > deadline:
                outcome.error = f"wall-clock budget of {wall:.0f} s exceeded"
                break
            if index > 0 and effective_restart > 0 and index % effective_restart == 0:
                assert process is not None
                process.close()
                try:
                    process = _boot()
                except (RunError, TimeoutError) as exc:
                    outcome.error = f"reload: {exc}"
                    break
            assert process is not None
            arrays, meta = loader()
            # Soft band is limit→SPEED_PENALTY_MULTIPLE×limit (N2). Count "slow"
            # only past the hard zero so early-stop failures do not erase the band.
            slow_ms = limit_ms * SPEED_PENALTY_MULTIPLE
            try:
                header, blobs, seconds = process.predict(item_id, arrays, meta, timeout)
            except TimeoutError as exc:
                # Fail this page, restart the container, keep scoring (N2).
                outcome.results[item_id] = ItemResult(
                    item_id, None, error=f"timeout: {exc}")
                failures += 1
                if process is not None:
                    process.close()
                try:
                    process = _boot()
                except (RunError, TimeoutError) as boot_exc:
                    outcome.error = f"reload after timeout: {boot_exc}"
                    break
                if failures > MAX_FAILURE_SHARE * total:
                    outcome.stopped_early = (
                        f"more than {MAX_FAILURE_SHARE:.0%} of items failed")
                    log.info("stopping after %d items: %s", index + 1, outcome.stopped_early)
                    break
                continue
            except RunError as exc:
                outcome.error = str(exc)
                break
            result = _result(item_id, header, blobs, seconds, lane, _grid(arrays, lane, layout),
                             meta)
            outcome.results[item_id] = result
            if result.error is not None:
                failures += 1
            elif seconds * 1000 / max(speed_factor, 1e-9) > slow_ms:
                slow += 1
            if failures > MAX_FAILURE_SHARE * total:
                outcome.stopped_early = f"more than {MAX_FAILURE_SHARE:.0%} of items failed"
            elif slow > SLOW_SHARE * total + 1:
                outcome.stopped_early = (
                    f"more than {SLOW_SHARE:.0%} of items over "
                    f"{SPEED_PENALTY_MULTIPLE:.0f}× the speed limit")
            if outcome.stopped_early:
                log.info("stopping after %d items: %s", index + 1, outcome.stopped_early)
                break
    finally:
        killed.set()
        if process is not None:
            process.close()

    for item_id, _ in pending:
        if item_id not in outcome.results:
            reason = outcome.stopped_early or outcome.error or "not run"
            outcome.results[item_id] = ItemResult(item_id, None, error=f"not run: {reason}")
    return outcome


def _result(
    item_id: str,
    header: Mapping[str, Any],
    blobs: Mapping[str, np.ndarray],
    seconds: float,
    lane: Lane,
    grid: tuple[int, int] | None,
    meta: Mapping[str, Any],
) -> ItemResult:
    if header.get("error"):
        return ItemResult(item_id, None, seconds=seconds, error=str(header["error"]))
    raw = dict(header)
    if "mask" in blobs:
        raw["mask"] = blobs["mask"]
    try:
        prediction = validate(raw, lane, grid=grid)
    except (OutputError, TypeError, ValueError) as exc:
        return ItemResult(item_id, None, seconds=seconds, error=f"invalid output: {exc}")
    return ItemResult(
        item_id,
        prediction.p_fake,
        mask=prediction.mask,
        source=prediction.source,
        seconds=seconds,
    )
