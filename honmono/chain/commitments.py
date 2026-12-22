"""What goes into the Commitments pallet (distributed training).

Each hotkey has one commitment slot per subnet, at most 128 bytes.

Legacy single-lane commitments (still decoded for compatibility)::

    dt1|<lane>|<round>|<digest32>[|<repo>]
    dg1|<lane>|<round>|<digest32>

Multi-lane, window-scoped commitments (V3, V9)::

    dt2|<window>|<repo>|s:<round>:<b64_96bit>,p:<round>:<b64_96bit>,d:<round>:<b64_96bit>
    dg2|s:<round>:<digest32>,p:<round>:<digest32>,d:<round>:<digest32>
"""

from __future__ import annotations

import base64
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Final

from honmono.core.constants import COMMITMENT_MAX_BYTES
from honmono.core.hashing import SHORT_DIGEST_CHARS, is_hex, short_digest

DT_UPDATE_TAG: Final[str] = "dt1"
DT_MULTI_UPDATE_TAG: Final[str] = "dt2"
DT_GLOBAL_TAG: Final[str] = "dg1"
DT_MULTI_GLOBAL_TAG: Final[str] = "dg2"
SEPARATOR: Final[str] = "|"
DT_LANES: Final[frozenset[str]] = frozenset(("scan", "photo", "digital"))
_LANE_TO_CODE: Final[dict[str, str]] = {"scan": "s", "photo": "p", "digital": "d"}
_CODE_TO_LANE: Final[dict[str, str]] = {"s": "scan", "p": "photo", "d": "digital"}
DT2_DIGEST_HEX_CHARS: Final[int] = 24  # 12 bytes = 96 bits = 16 unpadded base64url chars
DT2_DIGEST_B64_CHARS: Final[int] = 16
# Safe ceiling for a 3-lane dt2 payload with 5-digit window & 4-digit rounds inside 128 B (Review 5).
MAX_DT2_REPO_CHARS: Final[int] = 46


class CommitmentError(ValueError):
    pass


def _fit(payload: str) -> str:
    size = len(payload.encode("utf-8"))
    if size > COMMITMENT_MAX_BYTES:
        raise CommitmentError(
            f"commitment is {size} bytes; the chain allows {COMMITMENT_MAX_BYTES}."
        )
    return payload


def _hex24_to_b64(digest: str) -> str:
    hex24 = short_digest(digest, DT2_DIGEST_HEX_CHARS)
    return base64.urlsafe_b64encode(bytes.fromhex(hex24)).decode("ascii")


def _b64_to_hex24(token: str) -> str:
    raw = (token or "").strip()
    if len(raw) != DT2_DIGEST_B64_CHARS:
        raise CommitmentError(f"dt2 digest token must be {DT2_DIGEST_B64_CHARS} chars")
    try:
        decoded = base64.urlsafe_b64decode(raw.encode("ascii"))
    except Exception as exc:  # noqa: BLE001
        raise CommitmentError("invalid base64url digest") from exc
    if len(decoded) != DT2_DIGEST_HEX_CHARS // 2:
        raise CommitmentError("invalid digest byte length")
    return decoded.hex()


@dataclass(frozen=True, slots=True)
class OnChainCommitment:
    hotkey: str
    block: int
    raw: str


@dataclass(frozen=True, slots=True)
class DtUpdateCommitment:
    """Miner update pointer (decoded from ``dt1`` or one lane entry of ``dt2``)."""

    lane: str
    round_index: int
    digest: str
    repo: str = ""
    window: int | None = None

    def __post_init__(self) -> None:
        if self.lane not in DT_LANES:
            raise CommitmentError(f"lane must be one of {sorted(DT_LANES)}")
        if self.round_index < 0:
            raise CommitmentError("round must be a non-negative integer")
        if not (
            is_hex(self.digest, SHORT_DIGEST_CHARS)
            or is_hex(self.digest, DT2_DIGEST_HEX_CHARS)
        ):
            raise CommitmentError(
                f"digest must be {SHORT_DIGEST_CHARS} or {DT2_DIGEST_HEX_CHARS} hex characters"
            )
        if self.window is not None and int(self.window) < 0:
            raise CommitmentError("window must be a non-negative integer")
        repo = (self.repo or "").strip()
        if repo and (
            "|" in repo
            or "," in repo
            or ".." in repo
            or any(ch.isspace() for ch in repo)
            or repo.count("/") != 1
        ):
            raise CommitmentError("repo must look like org/name")

    def matches_digest(self, full_digest: str) -> bool:
        """Prefix match supporting both 32-hex (dt1) and 24-hex (dt2) commitments."""
        body = (full_digest or "").strip().lower()
        want = self.digest.strip().lower()
        return bool(want) and len(body) >= len(want) and body.startswith(want)

    @classmethod
    def for_update(
        cls,
        lane: str,
        round_index: int,
        digest: str,
        repo: str = "",
        *,
        window: int | None = None,
    ) -> DtUpdateCommitment:
        return cls(
            str(lane).strip().lower(),
            int(round_index),
            short_digest(digest),
            str(repo or "").strip(),
            window=None if window is None else int(window),
        )

    def encode(self) -> str:
        if self.window is not None:
            return DtMultiUpdateCommitment.for_lanes(
                window=int(self.window),
                repo=self.repo,
                lanes={self.lane: (self.round_index, self.digest)},
            ).encode()
        parts = [DT_UPDATE_TAG, self.lane, str(self.round_index), self.digest]
        if self.repo:
            parts.append(self.repo)
        return _fit(SEPARATOR.join(parts))

    @classmethod
    def decode(cls, raw: str) -> DtUpdateCommitment | None:
        parts = (raw or "").strip().split(SEPARATOR)
        if parts[0] != DT_UPDATE_TAG or len(parts) not in {4, 5}:
            return None
        if not parts[2].isdigit():
            return None
        repo = parts[4] if len(parts) == 5 else ""
        try:
            return cls(parts[1].lower(), int(parts[2]), parts[3].lower(), repo)
        except CommitmentError:
            return None


@dataclass(frozen=True, slots=True)
class DtMultiUpdateCommitment:
    """Multi-lane, window-scoped miner update: ``dt2|<window>|<repo>|s:<r>:<b64>,...`` (V3/V9)."""

    window: int
    repo: str
    entries: tuple[DtUpdateCommitment, ...]

    def __post_init__(self) -> None:
        if int(self.window) < 0:
            raise CommitmentError("window must be non-negative")
        repo = (self.repo or "").strip()
        if repo and (
            "|" in repo
            or "," in repo
            or ".." in repo
            or any(ch.isspace() for ch in repo)
            or repo.count("/") != 1
        ):
            raise CommitmentError("repo must look like org/name")
        if not self.entries:
            raise CommitmentError("dt2 requires at least one lane entry")
        seen: set[str] = set()
        for entry in self.entries:
            if entry.lane in seen:
                raise CommitmentError(f"duplicate lane {entry.lane!r} in dt2")
            seen.add(entry.lane)

    @classmethod
    def for_lanes(
        cls,
        *,
        window: int,
        repo: str = "",
        lanes: Mapping[str, tuple[int, str]],
    ) -> DtMultiUpdateCommitment:
        clean_repo = (repo or "").strip()
        items: list[DtUpdateCommitment] = []
        for lane in ("scan", "photo", "digital"):
            if lane not in lanes:
                continue
            r_idx, digest = lanes[lane]
            hex24 = short_digest(digest, DT2_DIGEST_HEX_CHARS)
            items.append(
                DtUpdateCommitment(
                    lane=lane,
                    round_index=int(r_idx),
                    digest=hex24,
                    repo=clean_repo,
                    window=int(window),
                )
            )
        return cls(window=int(window), repo=clean_repo, entries=tuple(items))

    def encode(self) -> str:
        encoded_entries = [
            f"{_LANE_TO_CODE[e.lane]}:{int(e.round_index)}:{_hex24_to_b64(e.digest)}"
            for e in self.entries
        ]
        return _fit(
            SEPARATOR.join((
                DT_MULTI_UPDATE_TAG,
                str(int(self.window)),
                self.repo,
                ",".join(encoded_entries),
            ))
        )

    @classmethod
    def decode(cls, raw: str) -> DtMultiUpdateCommitment | None:
        parts = (raw or "").strip().split(SEPARATOR)
        if len(parts) != 4 or parts[0] != DT_MULTI_UPDATE_TAG:
            return None
        if not parts[1].isdigit() or not parts[3]:
            return None
        window = int(parts[1])
        repo = parts[2].strip()
        entries: list[DtUpdateCommitment] = []
        for chunk in parts[3].split(","):
            bits = chunk.split(":")
            if len(bits) != 3 or bits[0] not in _CODE_TO_LANE or not bits[1].isdigit():
                return None
            try:
                hex24 = _b64_to_hex24(bits[2])
                entries.append(
                    DtUpdateCommitment(
                        lane=_CODE_TO_LANE[bits[0]],
                        round_index=int(bits[1]),
                        digest=hex24,
                        repo=repo,
                        window=window,
                    )
                )
            except CommitmentError:
                return None
        try:
            return cls(window=window, repo=repo, entries=tuple(entries))
        except CommitmentError:
            return None


@dataclass(frozen=True, slots=True)
class DtGlobalCommitment:
    """Global checkpoint announce: ``dg1|<lane>|<round>|<digest32>``."""

    lane: str
    round_index: int
    digest: str

    def __post_init__(self) -> None:
        if self.lane not in DT_LANES:
            raise CommitmentError(f"lane must be one of {sorted(DT_LANES)}")
        if self.round_index < 0:
            raise CommitmentError("round must be a non-negative integer")
        if not is_hex(self.digest, SHORT_DIGEST_CHARS):
            raise CommitmentError(f"digest must be {SHORT_DIGEST_CHARS} hex characters")

    @classmethod
    def for_global(cls, lane: str, round_index: int, digest: str) -> DtGlobalCommitment:
        return cls(str(lane).strip().lower(), int(round_index), short_digest(digest))

    def encode(self) -> str:
        return _fit(SEPARATOR.join((
            DT_GLOBAL_TAG, self.lane, str(self.round_index), self.digest,
        )))

    @classmethod
    def decode(cls, raw: str) -> DtGlobalCommitment | None:
        parts = (raw or "").strip().split(SEPARATOR)
        if len(parts) != 4 or parts[0] != DT_GLOBAL_TAG:
            return None
        if not parts[2].isdigit():
            return None
        try:
            return cls(parts[1].lower(), int(parts[2]), parts[3].lower())
        except CommitmentError:
            return None


@dataclass(frozen=True, slots=True)
class DtMultiGlobalCommitment:
    """Multi-lane owner global pin: ``dg2|s:<r>:<d32>,p:<r>:<d32>,d:<r>:<d32>`` (V3/D12)."""

    entries: tuple[DtGlobalCommitment, ...]

    def __post_init__(self) -> None:
        if not self.entries:
            raise CommitmentError("dg2 requires at least one lane entry")
        seen: set[str] = set()
        for entry in self.entries:
            if entry.lane in seen:
                raise CommitmentError(f"duplicate lane {entry.lane!r} in dg2")
            seen.add(entry.lane)

    @classmethod
    def for_lanes(cls, lanes: Mapping[str, tuple[int, str]]) -> DtMultiGlobalCommitment:
        items: list[DtGlobalCommitment] = []
        for lane in ("scan", "photo", "digital"):
            if lane not in lanes:
                continue
            r_idx, digest = lanes[lane]
            items.append(DtGlobalCommitment.for_global(lane, int(r_idx), digest))
        return cls(entries=tuple(items))

    def by_lane(self) -> dict[str, DtGlobalCommitment]:
        return {e.lane: e for e in self.entries}

    def for_lane(self, lane: str) -> DtGlobalCommitment | None:
        return self.by_lane().get(str(lane).strip().lower())

    def encode(self) -> str:
        body = ",".join(
            f"{_LANE_TO_CODE[e.lane]}:{int(e.round_index)}:{e.digest}"
            for e in self.entries
        )
        return _fit(SEPARATOR.join((DT_MULTI_GLOBAL_TAG, body)))

    @classmethod
    def decode(cls, raw: str) -> DtMultiGlobalCommitment | None:
        parts = (raw or "").strip().split(SEPARATOR)
        if len(parts) != 2 or parts[0] != DT_MULTI_GLOBAL_TAG or not parts[1]:
            return None
        entries: list[DtGlobalCommitment] = []
        for chunk in parts[1].split(","):
            bits = chunk.split(":")
            if len(bits) != 3 or bits[0] not in _CODE_TO_LANE or not bits[1].isdigit():
                return None
            try:
                entries.append(
                    DtGlobalCommitment(_CODE_TO_LANE[bits[0]], int(bits[1]), bits[2].lower())
                )
            except CommitmentError:
                return None
        try:
            return cls(entries=tuple(entries))
        except CommitmentError:
            return None


def dt_updates(
    rows: Iterable[OnChainCommitment], before_block: int,
) -> list[tuple[str, int, DtUpdateCommitment]]:
    """Valid ``dt1`` and ``dt2`` commitments written before ``before_block``, in commit order."""
    found: list[tuple[str, int, DtUpdateCommitment]] = []
    for row in rows:
        if row.block >= before_block:
            continue
        multi = DtMultiUpdateCommitment.decode(row.raw)
        if multi is not None:
            for entry in multi.entries:
                found.append((row.hotkey, row.block, entry))
            continue
        decoded = DtUpdateCommitment.decode(row.raw)
        if decoded is not None:
            found.append((row.hotkey, row.block, decoded))
    return sorted(found, key=lambda e: (e[1], e[0], e[2].lane))


def dt_globals(rows: Iterable[OnChainCommitment], owner: str) -> dict[str, DtGlobalCommitment]:
    """Latest owner ``dg2`` (or ``dg1``) commitments mapped by lane."""
    latest: tuple[int, dict[str, DtGlobalCommitment]] | None = None
    for row in rows:
        if row.hotkey != owner:
            continue
        multi = DtMultiGlobalCommitment.decode(row.raw)
        if multi is not None:
            if latest is None or row.block >= latest[0]:
                latest = (row.block, multi.by_lane())
            continue
        single = DtGlobalCommitment.decode(row.raw)
        if single is not None and (latest is None or row.block >= latest[0]):
            latest = (row.block, {single.lane: single})
    return {} if latest is None else latest[1]


def dt_global(
    rows: Iterable[OnChainCommitment], owner: str, lane: str | None = None,
) -> DtGlobalCommitment | None:
    """Latest ``dg2``/``dg1`` commitment from the owner hotkey (optionally filtered by lane)."""
    by_lane = dt_globals(rows, owner)
    if not by_lane:
        return None
    if lane is not None:
        return by_lane.get(str(lane).strip().lower())
    if len(by_lane) == 1:
        return next(iter(by_lane.values()))
    for candidate in ("scan", "photo", "digital"):
        if candidate in by_lane:
            return by_lane[candidate]
    return next(iter(by_lane.values()))
