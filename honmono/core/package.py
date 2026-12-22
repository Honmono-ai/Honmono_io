"""The model package: what a miner submits (spec: "Interface 1").

A submission is one Hugging Face repository revision with one folder per
lane the miner enters::

    scan/                       any subset of scan/, photo/, digital/
      model_config.yaml         name, version, lane, dtype, preprocessing
      model.py                  load_model(weights_path, config) -> detector
      model.safetensors         weights only; no pickle formats
    photo/
      ...

Only files inside the lane folders are part of the submission. Everything
else in the repository (README, .gitattributes) is ignored, never
downloaded, and not hashed.

The submission digest is ``tree_digest`` over every lane file, with paths
relative to the repository root (``scan/model.py``). Its first 32 hex
characters go on chain.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Final

import yaml

from honmono.core.hashing import sha256_file, tree_digest
from honmono.core.lanes import LANES, Lane, spec_for
from honmono.media.preprocess import Prep, PreprocessError, parse_preprocessing

CONFIG_FILE: Final[str] = "model_config.yaml"
CODE_FILE: Final[str] = "model.py"
WEIGHTS_FILE: Final[str] = "model.safetensors"
ALLOWED_SUFFIXES: Final[frozenset[str]] = frozenset(
    {".py", ".yaml", ".yml", ".json", ".txt", ".md", ".safetensors"}
)
# Per-type caps so a miner cannot blow validator RAM/time before the digest check (C1).
MAX_TEXT_BYTES: Final[int] = 1 * 1024 * 1024  # .py / .yaml / .yml / .json / .txt / .md
MAX_WEIGHTS_BYTES: Final[int] = 512 * 1024 * 1024
# float32 only. float16 disagrees across CPUs and would split validator weights.
DTYPES: Final[frozenset[str]] = frozenset({"float32"})
DTYPE_ALIASES: Final[dict[str, str]] = {"fp32": "float32"}
MAX_FILES_PER_LANE: Final[int] = 64
MAX_YAML_NODES: Final[int] = 2_000
SAFETENSORS_HEADER_LIMIT: Final[int] = 100 * 1024 * 1024


class PackageError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class ModelConfig:
    name: str
    version: str
    lane: Lane
    dtype: str
    preprocessing: Prep
    raw: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def parse(cls, data: Any, lane: Lane) -> ModelConfig:
        if not isinstance(data, Mapping):
            raise PackageError(f"{CONFIG_FILE} must be a mapping")
        raw_name, raw_version = data.get("name"), data.get("version")
        if not isinstance(raw_name, str) or not isinstance(raw_version, str):
            raise PackageError("name and version must be strings")
        name, version = raw_name.strip(), raw_version.strip()
        if not name or len(name) > 64:
            raise PackageError("name is required and at most 64 characters")
        if not version or len(version) > 32:
            raise PackageError("version is required and at most 32 characters")
        # "modality" is accepted as another name for "lane" (plain classifier packages).
        raw_lane = data.get("lane") if data.get("lane") is not None else data.get("modality")
        if not isinstance(raw_lane, str):
            raise PackageError("lane must be a string")
        declared = Lane.parse(raw_lane)
        if declared is not lane:
            raise PackageError(f"config says lane {declared.value!r} but sits in {lane.value}/")
        raw_dtype = data.get("dtype", "float32")
        if not isinstance(raw_dtype, str):
            raise PackageError("dtype must be a string")
        dtype = DTYPE_ALIASES.get(raw_dtype.strip().lower(), raw_dtype.strip().lower())
        if dtype not in DTYPES:
            raise PackageError(f"dtype must be one of {', '.join(sorted(DTYPES))}")
        block = data.get("preprocessing") or {}
        if not isinstance(block, Mapping):
            raise PackageError("preprocessing must be a mapping")
        try:
            prep = parse_preprocessing(lane, dict(block))
        except PreprocessError as exc:
            raise PackageError(f"preprocessing: {exc}") from exc
        return cls(name, version, lane, dtype, prep, dict(data))

    @classmethod
    def load(cls, path: Path, lane: Lane) -> ModelConfig:
        raw = path.read_bytes()
        if len(raw) > MAX_TEXT_BYTES:
            raise PackageError(f"{CONFIG_FILE} is {len(raw)} bytes; limit is {MAX_TEXT_BYTES}")
        try:
            data = load_yaml_no_aliases(raw.decode("utf-8"))
        except yaml.YAMLError as exc:
            raise PackageError(f"{CONFIG_FILE} is not valid YAML: {exc}") from exc
        return cls.parse(data, lane)


def load_yaml_no_aliases(text: str) -> Any:
    """Safe YAML load that rejects aliases/anchors (YAML bomb defense)."""

    class _Loader(yaml.SafeLoader):
        def __init__(self, stream):  # noqa: ANN001
            super().__init__(stream)
            self._nodes = 0

        def compose_node(self, parent, index):  # noqa: ANN001
            if self.check_event(yaml.AliasEvent):
                raise yaml.YAMLError("YAML aliases are not allowed")
            self._nodes += 1
            if self._nodes > MAX_YAML_NODES:
                raise yaml.YAMLError(f"YAML exceeds {MAX_YAML_NODES} nodes")
            return super().compose_node(parent, index)

    return yaml.load(text, Loader=_Loader)


@dataclass(frozen=True, slots=True)
class LanePackage:
    lane: Lane
    root: Path  # the lane folder on disk
    files: Mapping[str, tuple[str, int]]  # repo relative path -> (sha256, size)
    config: ModelConfig

    @property
    def digest(self) -> str:
        """Digest of this lane alone, used to spot identical copies."""
        return tree_digest(self.files)

    @property
    def size(self) -> int:
        return sum(size for _, size in self.files.values())

    @property
    def weights_path(self) -> Path:
        return self.root / WEIGHTS_FILE


@dataclass(frozen=True, slots=True)
class Submission:
    root: Path
    lanes: Mapping[Lane, LanePackage]

    @property
    def files(self) -> dict[str, tuple[str, int]]:
        merged: dict[str, tuple[str, int]] = {}
        for package in self.lanes.values():
            merged.update(package.files)
        return merged

    @property
    def digest(self) -> str:
        return tree_digest(self.files)


def lane_of(path: str) -> Lane | None:
    """The lane a repository path belongs to, or None when it is not package content."""
    parts = PurePosixPath(path).parts
    if len(parts) < 2:
        return None
    try:
        lane = Lane(parts[0])
    except ValueError:
        return None
    if any(part.startswith(".") for part in parts):
        # Hidden paths under a lane folder are refused (not silently ignored) — C1.
        raise PackageError(f"{path}: hidden paths inside a lane folder are not allowed")
    return lane


def max_bytes_for_suffix(suffix: str) -> int:
    if suffix == ".safetensors":
        return MAX_WEIGHTS_BYTES
    if suffix in ALLOWED_SUFFIXES:
        return MAX_TEXT_BYTES
    return 0


def check_remote_listing(paths: Iterable[str], sizes: Mapping[str, int] | None = None) -> list[str]:
    """Refuse a repository listing before downloading anything from it.

    Returns the exact allow-list of package paths that may be downloaded.
    """
    totals: dict[Lane, int] = {}
    counts: dict[Lane, int] = {}
    allowed: list[str] = []
    for path in paths:
        try:
            lane = lane_of(path)
        except PackageError:
            raise
        if lane is None:
            continue
        suffix = PurePosixPath(path).suffix.lower()
        if suffix not in ALLOWED_SUFFIXES:
            raise PackageError(f"{path}: file type {suffix or '(none)'} is not allowed")
        size = int((sizes or {}).get(path, 0))
        limit = max_bytes_for_suffix(suffix)
        if size > limit:
            raise PackageError(f"{path}: {size} bytes exceeds the {limit} byte limit for {suffix}")
        counts[lane] = counts.get(lane, 0) + 1
        totals[lane] = totals.get(lane, 0) + size
        allowed.append(path)
    if not counts:
        raise PackageError("the repository has no scan/, photo/ or digital/ package folder")
    for lane, count in counts.items():
        if count > MAX_FILES_PER_LANE:
            raise PackageError(f"{lane.value}/ has {count} files; at most {MAX_FILES_PER_LANE}")
        limit = spec_for(lane).max_package_bytes
        if totals[lane] > limit:
            raise PackageError(f"{lane.value}/ is {totals[lane]} bytes; the limit is {limit}")
    return allowed


def check_safetensors(path: Path) -> None:
    """Read a safetensors header without loading any tensor or running code."""
    import json
    import struct

    with open(path, "rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise PackageError(f"{path.name} is too short to be safetensors")
        (length,) = struct.unpack("<Q", prefix)
        if length <= 0 or length > SAFETENSORS_HEADER_LIMIT:
            raise PackageError(f"{path.name} has an invalid safetensors header")
        try:
            header = json.loads(handle.read(length))
        except ValueError as exc:
            raise PackageError(f"{path.name} header is not JSON") from exc
    if not isinstance(header, dict) or not any(k != "__metadata__" for k in header):
        raise PackageError(f"{path.name} holds no tensors")


def scan_lane(root: Path, lane: Lane, *, check_code: bool = True) -> LanePackage:
    folder = root / lane.value
    files: dict[str, tuple[str, int]] = {}
    for path in sorted(folder.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        try:
            if lane_of(rel) is None:
                continue
        except PackageError:
            raise
        suffix = path.suffix.lower()
        if suffix not in ALLOWED_SUFFIXES:
            raise PackageError(f"{rel}: file type {suffix or '(none)'} is not allowed")
        size = path.stat().st_size
        limit = max_bytes_for_suffix(suffix)
        if size > limit:
            raise PackageError(f"{rel}: {size} bytes exceeds the {limit} byte limit for {suffix}")
        if suffix == ".safetensors":
            check_safetensors(path)
        files[rel] = (sha256_file(path), size)

    for required in (CONFIG_FILE, CODE_FILE, WEIGHTS_FILE):
        if f"{lane.value}/{required}" not in files:
            raise PackageError(f"{lane.value}/{required} is missing")
    if len(files) > MAX_FILES_PER_LANE:
        raise PackageError(f"{lane.value}/ has {len(files)} files; at most {MAX_FILES_PER_LANE}")
    size = sum(s for _, s in files.values())
    limit = spec_for(lane).max_package_bytes
    if size > limit:
        raise PackageError(f"{lane.value}/ is {size} bytes; the limit is {limit}")

    config = ModelConfig.load(folder / CONFIG_FILE, lane)
    if check_code:
        from honmono.sandbox.policy import check_package_code

        violations = check_package_code(folder)
        if violations:
            listed = "; ".join(str(v) for v in violations[:10])
            raise PackageError(f"{lane.value}/ code is not allowed: {listed}")
    return LanePackage(lane=lane, root=folder, files=files, config=config)


def scan_submission(root: str | Path, *, check_code: bool = True) -> Submission:
    """Validate a submission folder and hash it. Raises PackageError."""
    root = Path(root)
    if not root.is_dir():
        raise PackageError(f"{root} is not a folder")
    lanes = {
        lane: scan_lane(root, lane, check_code=check_code)
        for lane in LANES
        if (root / lane.value).is_dir()
    }
    if not lanes:
        raise PackageError("no scan/, photo/ or digital/ folder found")
    return Submission(root=root, lanes=lanes)
