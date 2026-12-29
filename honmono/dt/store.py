"""Filesystem object store mimicking R2/HF for DT globals and updates."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

from honmono.core.hashing import sha256_file
from honmono.dt.constants import DIGEST_FILE, GLOBAL_WEIGHTS

_ROUND_DIR: re.Pattern[str] = re.compile(r"^r(\d+)$")


def _replace_dir(src: Path, dest: Path) -> None:
    """Copy ``src`` onto ``dest`` without deleting the previous tree first."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.tmp"
    bak = dest.parent / f".{dest.name}.bak"
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(src, tmp)
    if bak.exists():
        shutil.rmtree(bak)
    if dest.exists():
        dest.rename(bak)
    tmp.rename(dest)
    if bak.exists():
        shutil.rmtree(bak)


class FileStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def put_global(self, lane: str, round_index: int, src_dir: Path) -> str:
        dest = self._global_dir(lane, round_index)
        _replace_dir(Path(src_dir), dest)
        digest = sha256_file(dest / GLOBAL_WEIGHTS)
        (dest / DIGEST_FILE).write_text(digest + "\n", encoding="utf-8")
        return digest

    def get_global(self, lane: str, round_index: int | None = None) -> Path:
        if round_index is not None:
            path = self._global_dir(lane, round_index)
            if not path.is_dir():
                raise FileNotFoundError(f"no global for {lane!r} round {round_index}")
            return path
        latest = self._latest_round(self.root / "global" / lane)
        if latest is None:
            raise FileNotFoundError(f"no global checkpoints for lane {lane!r}")
        return self._global_dir(lane, latest)

    def put_update(self, lane: str, round_index: int, hotkey: str, src_dir: Path) -> str:
        from honmono.dt.update import compute_update_digest

        dest = self._update_dir(lane, round_index, hotkey)
        _replace_dir(Path(src_dir), dest)
        digest = compute_update_digest(dest, require_manifest=False)
        (dest / DIGEST_FILE).write_text(digest + "\n", encoding="utf-8")
        return digest

    def list_updates(self, lane: str, round_index: int) -> list[Path]:
        base = self.root / "updates" / lane / f"r{int(round_index)}"
        if not base.is_dir():
            return []
        return sorted(p for p in base.iterdir() if p.is_dir())

    def put_aggregate(self, lane: str, round_index: int, report_dict: dict[str, Any]) -> Path:
        dest = self.root / "aggregates" / lane / f"r{int(round_index)}"
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / "aggregate.json"
        path.write_text(json.dumps(report_dict, indent=2, sort_keys=True), encoding="utf-8")
        return path

    def get_aggregate(self, lane: str, round_index: int) -> dict[str, Any] | None:
        path = self.root / "aggregates" / lane / f"r{int(round_index)}" / "aggregate.json"
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def put_receipt(self, lane: str, round_index: int, hotkey: str, receipt_dict: dict[str, Any]) -> Path:
        dest = self.root / "aggregates" / lane / f"r{int(round_index)}" / "receipts"
        dest.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", hotkey)[:96] or "unknown"
        path = dest / f"{safe}.json"
        path.write_text(json.dumps(receipt_dict, indent=2, sort_keys=True), encoding="utf-8")
        return path

    def mark_window(self, lane: str, window: int, payload: dict[str, Any]) -> None:
        dest = self.root / "windows" / lane
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / f"w{int(window)}.json"
        path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    def window_report(self, lane: str, window: int) -> dict[str, Any] | None:
        path = self.root / "windows" / lane / f"w{int(window)}.json"
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None

    def put_window_pending(self, lane: str, window: int, payload: dict[str, Any]) -> Path:
        """Persist scored window state while awaiting peer consensus (V6)."""
        dest = self.root / "windows_pending" / lane
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / f"w{int(window)}.json"
        path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        return path

    def get_window_pending(self, lane: str, window: int) -> dict[str, Any] | None:
        path = self.root / "windows_pending" / lane / f"w{int(window)}.json"
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except json.JSONDecodeError:
            return None

    def clear_window_pending(self, lane: str, window: int) -> None:
        path = self.root / "windows_pending" / lane / f"w{int(window)}.json"
        if path.is_file():
            path.unlink()

    def mark_window_weights(self, window: int, payload: dict[str, Any]) -> Path:
        """Record combined chain weight submission for a window (V4/L5)."""
        dest = self.root / "window_weights"
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / f"w{int(window)}.json"
        path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        return path

    def window_weights_report(self, window: int) -> dict[str, Any] | None:
        path = self.root / "window_weights" / f"w{int(window)}.json"
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except json.JSONDecodeError:
            return None

    def put_round_sketches(
        self,
        lane: str,
        round_index: int,
        window: int,
        *,
        digests: list[str] | dict[str, str],
        projections: list[list[float]] | dict[str, list[float]],
    ) -> Path:
        """Persist revealed update sketches with hotkey attribution for stalled-round anti-copy (V9/F3)."""
        dest = self.root / "round_sketches" / lane / f"r{int(round_index)}"
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / f"w{int(window)}.json"
        entries: list[dict[str, Any]] = []
        if isinstance(digests, dict) or isinstance(projections, dict):
            dig_map = dict(digests) if isinstance(digests, dict) else {}
            proj_map = dict(projections) if isinstance(projections, dict) else {}
            all_hks = sorted(set(dig_map) | set(proj_map))
            for hk in all_hks:
                entries.append(
                    {
                        "hotkey": str(hk),
                        "digest": str(dig_map.get(hk, "")),
                        "projection": [float(x) for x in (proj_map.get(hk) or [])],
                    }
                )
            flat_digests = [e["digest"] for e in entries if e["digest"]]
            flat_projs = [e["projection"] for e in entries if e["projection"]]
        else:
            flat_digests = [str(d) for d in digests]
            flat_projs = [[float(x) for x in p] for p in projections]
        payload = {
            "window": int(window),
            "digests": flat_digests,
            "projections": flat_projs,
            "entries": entries,
        }
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def get_prior_round_sketches(
        self, lane: str, round_index: int, *, before_window: int,
    ) -> tuple[set[str], list[list[float]]]:
        """Load revealed digests and projection vectors from earlier windows of the same round (V9)."""
        dest = self.root / "round_sketches" / lane / f"r{int(round_index)}"
        if not dest.is_dir():
            return set(), []
        digests: set[str] = set()
        projections: list[list[float]] = []
        for path in sorted(dest.glob("w*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                w = int(data.get("window", -1))
                if w >= int(before_window):
                    continue
                for d in data.get("digests") or []:
                    digests.add(str(d))
                for p in data.get("projections") or []:
                    if isinstance(p, list) and p:
                        projections.append([float(x) for x in p])
            except (ValueError, TypeError, json.JSONDecodeError):
                continue
        return digests, projections

    def get_prior_round_sketches_by_hotkey(
        self, lane: str, round_index: int, *, before_window: int,
    ) -> list[tuple[str, str, list[float]]]:
        """Load ``(hotkey, digest, projection)`` tuples from earlier windows of this round (F3).

        Enables anti-copy to ignore a miner's own earlier stalled-round updates while still
        blocking copies of other miners' updates.
        """
        dest = self.root / "round_sketches" / lane / f"r{int(round_index)}"
        if not dest.is_dir():
            return []
        out: list[tuple[str, str, list[float]]] = []
        for path in sorted(dest.glob("w*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                w = int(data.get("window", -1))
                if w >= int(before_window):
                    continue
                entries = data.get("entries")
                if isinstance(entries, list) and entries:
                    for e in entries:
                        if not isinstance(e, dict):
                            continue
                        hk = str(e.get("hotkey") or "")
                        dig = str(e.get("digest") or "")
                        proj = [float(x) for x in (e.get("projection") or [])]
                        if dig or proj:
                            out.append((hk, dig, proj))
                else:
                    # Legacy unattributed sketches (backward compatibility)
                    digs = [str(d) for d in (data.get("digests") or [])]
                    projs = [
                        [float(x) for x in p]
                        for p in (data.get("projections") or [])
                        if isinstance(p, list) and p
                    ]
                    n = max(len(digs), len(projs))
                    for i in range(n):
                        out.append(
                            ("", digs[i] if i < len(digs) else "", projs[i] if i < len(projs) else [])
                        )
            except (ValueError, TypeError, json.JSONDecodeError):
                continue
        return out

    def put_round_winner_sketches(
        self,
        lane: str,
        round_index: int,
        *,
        digests: dict[str, str],
        projections: dict[str, list[float]],
    ) -> Path:
        """Persist winning update sketches for round ``r`` so replaying them on ``r+1`` is caught."""
        dest = self.root / "round_winners" / lane
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / f"r{int(round_index)}.json"
        entries = [
            {
                "hotkey": str(hk),
                "digest": str(digests.get(hk, "")),
                "projection": [float(x) for x in (projections.get(hk) or [])],
            }
            for hk in sorted(set(digests) | set(projections))
        ]
        path.write_text(
            json.dumps({"round": int(round_index), "entries": entries}), encoding="utf-8",
        )
        return path

    def get_prev_round_winner_sketches(
        self, lane: str, round_index: int, *, lookback_rounds: int = 5,
    ) -> list[tuple[str, str, list[float]]]:
        """Load winning sketches from the last ``lookback_rounds`` rounds to block replays."""
        if int(round_index) <= 0:
            return []
        out: list[tuple[str, str, list[float]]] = []
        start_r = max(0, int(round_index) - max(1, int(lookback_rounds)))
        for prev_r in range(start_r, int(round_index)):
            path = self.root / "round_winners" / lane / f"r{prev_r}.json"
            if not path.is_file():
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (ValueError, TypeError, json.JSONDecodeError):
                continue
            for e in data.get("entries") or []:
                if not isinstance(e, dict):
                    continue
                hk = str(e.get("hotkey") or "")
                dig = str(e.get("digest") or "")
                proj = [float(x) for x in (e.get("projection") or [])]
                if dig or proj:
                    out.append((hk, dig, proj))
        return out

    def put_committed_update(
        self, lane: str, round_index: int, hotkey: str, src_dir: Path,
    ) -> Path:
        """Snapshot the exact files of the last on-chain committed update (F2)."""
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", hotkey)[:96] or "unknown"
        dest = self.root / "miner" / "committed" / lane / f"r{int(round_index)}" / safe
        if dest.exists():
            shutil.rmtree(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src_dir, dest)
        return dest

    def get_committed_update(
        self, lane: str, round_index: int, hotkey: str,
    ) -> Path | None:
        """Return snapshot dir of the last on-chain committed update if present (F2)."""
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", hotkey)[:96] or "unknown"
        dest = self.root / "miner" / "committed" / lane / f"r{int(round_index)}" / safe
        return dest if dest.is_dir() else None

    def lock_window_global(
        self, lane: str, window: int, *, round_index: int, digest: str,
    ) -> Path:
        """Pin ``(round_index, digest)`` for window ``w`` so model swaps only apply next window (Issue 3)."""
        dest = self.root / "window_globals" / lane
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / f"w{int(window)}.json"
        if not path.is_file():
            payload = {
                "window": int(window),
                "round": int(round_index),
                "digest": str(digest).strip().lower(),
            }
            path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        return path

    def get_window_global(self, lane: str, window: int) -> tuple[int, str] | None:
        """Return locked ``(round_index, digest)`` for window ``w``, or ``None`` if unlocked (Issue 3)."""
        path = self.root / "window_globals" / lane / f"w{int(window)}.json"
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("round") is not None:
                return int(data["round"]), str(data.get("digest") or "").strip().lower()
        except (ValueError, TypeError, json.JSONDecodeError):
            pass
        return None

    def miner_commit_state(self, hotkey: str, window: int) -> dict[str, Any]:
        """Shared multi-lane commit state for one hotkey in one window (V3)."""
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", hotkey)[:96] or "unknown"
        path = self.root / "miner" / "multi_commit" / safe / f"w{int(window)}.json"
        if not path.is_file():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except json.JSONDecodeError:
            return {}

    def save_miner_commit_state(self, hotkey: str, window: int, payload: dict[str, Any]) -> Path:
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", hotkey)[:96] or "unknown"
        path = self.root / "miner" / "multi_commit" / safe / f"w{int(window)}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        return path

    def list_receipts(self, lane: str, round_index: int) -> list[dict[str, Any]]:
        dest = self.root / "aggregates" / lane / f"r{int(round_index)}" / "receipts"
        if not dest.is_dir():
            return []
        out: list[dict[str, Any]] = []
        for path in sorted(dest.glob("*.json")):
            try:
                out.append(json.loads(path.read_text(encoding="utf-8")))
            except json.JSONDecodeError:
                continue
        return out

    def put_pending_global(self, lane: str, round_index: int, src_dir: Path) -> Path:
        dest = self.root / "pending" / lane / f"r{int(round_index)}"
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(src_dir, dest)
        return dest

    def get_pending_global(self, lane: str, round_index: int) -> Path | None:
        dest = self.root / "pending" / lane / f"r{int(round_index)}"
        return dest if dest.is_dir() else None

    def clear_pending_global(self, lane: str, round_index: int) -> None:
        dest = self.root / "pending" / lane / f"r{int(round_index)}"
        if dest.exists():
            shutil.rmtree(dest)

    def bump_missing_global(self, lane: str, window: int) -> int:
        """Increment and return consecutive ``missing_global`` ticks for ``(lane, window)`` (G3)."""
        dest = self.root / "missing_global" / lane
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / f"w{int(window)}.json"
        count = 0
        if path.is_file():
            try:
                count = int(json.loads(path.read_text(encoding="utf-8")).get("count", 0))
            except (ValueError, TypeError, json.JSONDecodeError):
                count = 0
        count += 1
        path.write_text(json.dumps({"window": int(window), "count": count}), encoding="utf-8")
        return count

    def clear_missing_global(self, lane: str, window: int) -> None:
        path = self.root / "missing_global" / lane / f"w{int(window)}.json"
        if path.is_file():
            path.unlink()

    def bump_pending_mismatch(
        self, lane: str, round_index: int, *, window: int | None = None,
    ) -> int:
        """Record a ``global_pending_mismatch`` strike per distinct window (I1).

        Multiple ticks inside the same window count as a single window strike so
        short poll intervals cannot bypass the F2 pending-merge check within minutes.
        """
        dest = self.root / "pending_mismatch" / lane
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / f"r{int(round_index)}.json"
        windows: set[int] = set()
        if path.is_file():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                for w in raw.get("windows") or []:
                    windows.add(int(w))
            except (ValueError, TypeError, json.JSONDecodeError):
                windows = set()
        if window is not None:
            windows.add(int(window))
        else:
            # Fallback if caller omitted window: assign a monotonic synthetic slot.
            next_slot = (max(windows) + 1) if windows else 0
            windows.add(next_slot)
        ordered = sorted(windows)
        path.write_text(
            json.dumps({"round": int(round_index), "windows": ordered, "count": len(ordered)}),
            encoding="utf-8",
        )
        return len(ordered)

    def pending_mismatch_windows(self, lane: str, round_index: int) -> list[int]:
        path = self.root / "pending_mismatch" / lane / f"r{int(round_index)}.json"
        if not path.is_file():
            return []
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return sorted(int(w) for w in (raw.get("windows") or []))
        except (ValueError, TypeError, json.JSONDecodeError):
            return []

    def clear_pending_mismatch(self, lane: str, round_index: int) -> None:
        path = self.root / "pending_mismatch" / lane / f"r{int(round_index)}.json"
        if path.is_file():
            path.unlink()

    def has_pin_attestation(self, lane: str, round_index: int, digest: str) -> bool:
        path = self.root / "pin_attestations" / lane / f"r{int(round_index)}.json"
        if not path.is_file():
            return False
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return str(data.get("digest") or "").lower() == str(digest).strip().lower()
        except (ValueError, TypeError, json.JSONDecodeError):
            return False

    def mark_pin_attestation(self, lane: str, round_index: int, digest: str) -> Path:
        dest = self.root / "pin_attestations" / lane
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / f"r{int(round_index)}.json"
        path.write_text(
            json.dumps({"round": int(round_index), "digest": str(digest).strip().lower()}),
            encoding="utf-8",
        )
        return path

    def record_reporting_validators(
        self, lane: str, window: int, proposers: list[str] | set[str],
    ) -> Path:
        """Record permit-holding validators that sent a valid receipt in ``window`` (F3)."""
        dest = self.root / "reporting_validators" / lane
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / f"w{int(window)}.json"
        existing: set[str] = set()
        if path.is_file():
            try:
                old = json.loads(path.read_text(encoding="utf-8"))
                existing.update(str(x) for x in (old.get("proposers") or []))
            except json.JSONDecodeError:
                pass
        existing.update(str(p).strip() for p in proposers if str(p).strip())
        path.write_text(
            json.dumps({"window": int(window), "proposers": sorted(existing)}, sort_keys=True),
            encoding="utf-8",
        )
        return path

    def active_reporting_validators(
        self, lane: str, *, current_window: int, lookback: int = 6,
    ) -> set[str]:
        """Validators that sent a valid receipt within the last ``lookback`` windows (F3)."""
        dest = self.root / "reporting_validators" / lane
        if not dest.is_dir():
            return set()
        min_w = int(current_window) - max(1, int(lookback))
        out: set[str] = set()
        for path in sorted(dest.glob("w*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                w = int(data.get("window", -1))
                if min_w <= w <= int(current_window):
                    out.update(str(x) for x in (data.get("proposers") or []) if str(x).strip())
            except (ValueError, TypeError, json.JSONDecodeError):
                continue
        return out

    def prune_old_rounds(self, lane: str, *, keep_rounds: int = 3) -> dict[str, int]:
        """Remove old round updates, aggregates, sketches, and miner work folders (Review 5 Low)."""
        keep = max(1, int(keep_rounds))
        removed = {"updates": 0, "aggregates": 0, "pending": 0, "sketches": 0, "miner_work": 0}
        for key, subdir in (
            ("updates", self.root / "updates" / lane),
            ("aggregates", self.root / "aggregates" / lane),
            ("pending", self.root / "pending" / lane),
            ("sketches", self.root / "round_sketches" / lane),
        ):
            if not subdir.is_dir():
                continue
            numbered: list[tuple[int, Path]] = []
            for p in subdir.iterdir():
                if p.is_dir():
                    m = _ROUND_DIR.match(p.name)
                    if m:
                        numbered.append((int(m.group(1)), p))
            numbered.sort(key=lambda item: item[0])
            for _, old_dir in numbered[:-keep]:
                shutil.rmtree(old_dir, ignore_errors=True)
                removed[key] += 1

        # Prune old per-window miner work folders (keep newest `keep` windows per hotkey).
        work_lane = self.root / "miner" / "work" / lane
        if work_lane.is_dir():
            for hk_dir in work_lane.iterdir():
                if not hk_dir.is_dir():
                    continue
                wins: list[tuple[int, Path]] = []
                for p in hk_dir.iterdir():
                    if p.is_dir() and p.name.startswith("w") and p.name[1:].isdigit():
                        wins.append((int(p.name[1:]), p))
                wins.sort(key=lambda item: item[0])
                for _, old_w in wins[:-keep]:
                    shutil.rmtree(old_w, ignore_errors=True)
                    removed["miner_work"] += 1
        return removed

    def _miner_mark_path(self, kind: str, lane: str, hotkey: str, window: int) -> Path:
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", hotkey)[:96] or "unknown"
        return self.root / "miner" / kind / lane / safe / f"w{int(window)}.json"

    def miner_mark(self, kind: str, lane: str, hotkey: str, window: int) -> dict[str, Any] | None:
        path = self._miner_mark_path(kind, lane, hotkey, window)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
        return data if isinstance(data, dict) else None

    def mark_miner(self, kind: str, lane: str, hotkey: str, window: int, payload: dict[str, Any]) -> Path:
        path = self._miner_mark_path(kind, lane, hotkey, window)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        return path

    def miner_work_dir(self, lane: str, hotkey: str, window: int) -> Path:
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", hotkey)[:96] or "unknown"
        return self.root / "miner" / "work" / lane / safe / f"w{int(window)}"

    def load_miner_work(
        self, lane: str, hotkey: str, window: int, *, global_digest: str,
    ) -> dict[str, Any] | None:
        dest = self.miner_work_dir(lane, hotkey, window)
        meta_path = dest / "work.json"
        weights_path = dest / GLOBAL_WEIGHTS
        if not meta_path.is_file() or not weights_path.is_file():
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
        if not isinstance(meta, dict):
            return None
        if str(meta.get("global_digest") or "") != str(global_digest):
            return None
        from safetensors.torch import load_file

        weights = load_file(str(weights_path))
        return {"meta": meta, "weights": weights, "path": dest}

    def save_miner_work(
        self,
        lane: str,
        hotkey: str,
        window: int,
        *,
        weights: dict[str, Any],
        global_digest: str,
        steps: int,
        digest: str,
        effective_samples: int = 0,
    ) -> Path:
        from safetensors.torch import save_file

        dest = self.miner_work_dir(lane, hotkey, window)
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True, exist_ok=True)
        save_file(weights, str(dest / GLOBAL_WEIGHTS))
        payload = {
            "global_digest": str(global_digest),
            "steps": int(steps),
            "digest": str(digest),
            "effective_samples": int(effective_samples),
        }
        (dest / "work.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        return dest

    def _global_dir(self, lane: str, round_index: int) -> Path:
        return self.root / "global" / lane / f"r{int(round_index)}"

    def _update_dir(self, lane: str, round_index: int, hotkey: str) -> Path:
        cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", (hotkey or "unknown").strip())
        cleaned = cleaned.replace("..", "_").strip(".")[:96] or "unknown"
        base = (self.root / "updates" / lane / f"r{int(round_index)}").resolve()
        candidate = (base / cleaned).resolve()
        if base not in candidate.parents and candidate != base:
            raise ValueError(f"unsafe hotkey path: {hotkey!r}")
        return self.root / "updates" / lane / f"r{int(round_index)}" / cleaned

    @staticmethod
    def _latest_round(base: Path) -> int | None:
        if not base.is_dir():
            return None
        rounds = []
        for path in base.iterdir():
            if not path.is_dir():
                continue
            match = _ROUND_DIR.match(path.name)
            if match:
                rounds.append(int(match.group(1)))
        return max(rounds) if rounds else None
