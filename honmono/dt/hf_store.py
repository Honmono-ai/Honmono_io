"""Hugging Face object store for DT globals and miner updates.

Layout inside ``HONMONO_DT_HF_REPO`` (prefix ``dt/`` by default)::

    dt/global/{lane}/r{N}/model.safetensors
    dt/global/{lane}/r{N}/global.json
    dt/global/{lane}/r{N}/digest
    dt/updates/{lane}/r{N}/{hotkey}/…
    dt/aggregates/{lane}/r{N}/aggregate.json

Local ``FileStore`` remains the working cache; this module mirrors to/from HF.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from honmono.core.hashing import sha256_file
from honmono.dt.constants import (
    DIGEST_FILE,
    DT_HF_PREFIX,
    DT_HF_PRIVATE,
    DT_HF_REPO,
    DT_HF_TOKEN,
    GLOBAL_META,
    GLOBAL_WEIGHTS,
    UPDATE_MANIFEST,
    UPDATE_WEIGHTS,
)
from honmono.dt.store import FileStore

log = logging.getLogger("honmono.dt.hf_store")
_SAFE_HOTKEY = re.compile(r"[^A-Za-z0-9._-]+")


class HfStoreError(RuntimeError):
    pass


def _api(token: str | None = None) -> Any:
    from huggingface_hub import HfApi

    return HfApi(token=token or DT_HF_TOKEN or None)


def safe_hotkey(hotkey: str) -> str:
    text = (hotkey or "unknown").strip() or "unknown"
    cleaned = _SAFE_HOTKEY.sub("_", text)
    return cleaned[:96] or "unknown"


@dataclass(frozen=True, slots=True)
class HfRef:
    repo: str
    revision: str
    path_in_repo: str

    def as_uri(self) -> str:
        rev = self.revision or "main"
        return f"hf://{self.repo}@{rev}/{self.path_in_repo}"

    @classmethod
    def parse(cls, uri: str) -> HfRef | None:
        text = (uri or "").strip()
        if not text.startswith("hf://"):
            return None
        body = text[5:]
        if "@" in body:
            repo, rest = body.split("@", 1)
            if "/" not in rest:
                return None
            revision, path = rest.split("/", 1)
        else:
            if "/" not in body:
                return None
            # hf://org/name/path… — first two segments are repo
            parts = body.split("/")
            if len(parts) < 3:
                return None
            repo = f"{parts[0]}/{parts[1]}"
            revision = "main"
            path = "/".join(parts[2:])
        return cls(repo=repo, revision=revision, path_in_repo=path)


class HfDtStore:
    """Push/pull DT artifacts to a canonical HF model repo; cache via FileStore."""

    def __init__(
        self,
        cache: FileStore | Path,
        *,
        repo: str | None = None,
        token: str | None = None,
        prefix: str | None = None,
        private: bool | None = None,
    ) -> None:
        self.cache = cache if isinstance(cache, FileStore) else FileStore(Path(cache))
        self.repo = (repo if repo is not None else DT_HF_REPO).strip()
        self.token = token if token is not None else (DT_HF_TOKEN or None)
        self.prefix = (prefix if prefix is not None else DT_HF_PREFIX).strip().strip("/")
        if private is None:
            private = DT_HF_PRIVATE in {"1", "true", "yes", "on"}
        self.private = bool(private)
        if not self.repo:
            raise HfStoreError(
                "set HONMONO_DT_HF_REPO (e.g. honmonolabo/monodetector) before using HfDtStore"
            )

    def _path(self, *parts: str) -> str:
        bits = [self.prefix] if self.prefix else []
        bits.extend(str(p).strip("/") for p in parts if str(p))
        return "/".join(bits)

    def ensure_repo(self) -> None:
        api = _api(self.token)
        api.create_repo(
            self.repo, repo_type="model", private=self.private, exist_ok=True,
        )

    def push_global(self, lane: str, round_index: int, src_dir: Path | None = None) -> HfRef:
        """Upload global checkpoint for ``lane``/``round`` (idempotent if digest already on HF)."""
        src = Path(src_dir) if src_dir is not None else self.cache.get_global(lane, round_index)
        weights = src / GLOBAL_WEIGHTS
        if not weights.is_file():
            raise HfStoreError(f"missing {GLOBAL_WEIGHTS} in {src}")
        digest = sha256_file(weights)
        (src / DIGEST_FILE).write_text(digest + "\n", encoding="utf-8")
        remote = self._path("global", lane, f"r{int(round_index)}")
        self.ensure_repo()
        api = _api(self.token)
        # Idempotency guard: if remote already holds the exact same digest, skip redundant upload.
        try:
            from huggingface_hub import hf_hub_download

            remote_dig_path = hf_hub_download(
                repo_id=self.repo,
                filename=f"{remote}/{DIGEST_FILE}",
                token=self.token,
            )
            remote_dig = Path(remote_dig_path).read_text(encoding="utf-8").strip().lower()
            if remote_dig == digest.lower():
                cached = self.cache._global_dir(lane, round_index)  # noqa: SLF001
                if src.resolve() != cached.resolve():
                    self.cache.put_global(lane, round_index, src)
                log.info("global %s r%s already on %s (idempotent skip)", lane, round_index, self.repo)
                return HfRef(self.repo, "main", remote)
        except Exception:  # noqa: BLE001 - not uploaded yet; proceed
            pass
        info = api.upload_folder(
            repo_id=self.repo,
            folder_path=str(src),
            path_in_repo=remote,
            commit_message=f"honmono dt global {lane} r{round_index} {digest[:12]}",
            allow_patterns=[GLOBAL_WEIGHTS, GLOBAL_META, DIGEST_FILE],
        )
        revision = str(getattr(info, "oid", "") or "main")
        # Keep local cache in sync when uploading from an external directory.
        cached = self.cache._global_dir(lane, round_index)  # noqa: SLF001
        if src.resolve() != cached.resolve():
            self.cache.put_global(lane, round_index, src)
        log.info("pushed global %s r%s → %s@%s", lane, round_index, self.repo, revision[:10])
        return HfRef(self.repo, revision, remote)

    def pull_global(self, lane: str, round_index: int | None = None) -> Path:
        """Download latest (or specific) global into the local FileStore cache (allowlist + size-bounded)."""
        from honmono.dt.constants import DT_MANIFEST_MAX_BYTES, DT_UPDATE_MAX_BYTES

        api = _api(self.token)
        if round_index is None:
            round_index = self._latest_remote_round(api, "global", lane)
            if round_index is None:
                raise FileNotFoundError(f"no remote global for lane {lane!r}")
        remote = self._path("global", lane, f"r{int(round_index)}")
        allowed = {
            GLOBAL_WEIGHTS: int(DT_UPDATE_MAX_BYTES),
            GLOBAL_META: int(DT_MANIFEST_MAX_BYTES),
            DIGEST_FILE: 1024,
        }
        with tempfile.TemporaryDirectory(prefix="honmono-hf-global-") as tmp:
            dest = Path(tmp) / "g"
            dest.mkdir()
            self._download_folder(api, remote, dest, allowed_files=allowed)
            if not (dest / GLOBAL_WEIGHTS).is_file():
                raise HfStoreError(f"remote {remote} missing {GLOBAL_WEIGHTS}")
            self.cache.put_global(lane, round_index, dest)
        return self.cache.get_global(lane, round_index)

    def push_update(self, lane: str, round_index: int, hotkey: str, src_dir: Path) -> HfRef:
        from honmono.dt.update import compute_update_digest

        src = Path(src_dir)
        if not (src / UPDATE_WEIGHTS).is_file():
            raise HfStoreError(f"missing {UPDATE_WEIGHTS} in {src}")
        digest = compute_update_digest(src, require_manifest=False)
        (src / DIGEST_FILE).write_text(digest + "\n", encoding="utf-8")
        key = safe_hotkey(hotkey)
        remote = self._path("updates", lane, f"r{int(round_index)}", key)
        self.ensure_repo()
        api = _api(self.token)
        # Cache locally first (miner_loop already does; keep consistent).
        self.cache.put_update(lane, round_index, hotkey, src)
        info = api.upload_folder(
            repo_id=self.repo,
            folder_path=str(src),
            path_in_repo=remote,
            commit_message=f"honmono dt update {lane} r{round_index} {key[:12]} {digest[:12]}",
            allow_patterns=[UPDATE_WEIGHTS, UPDATE_MANIFEST, DIGEST_FILE],
        )
        revision = str(getattr(info, "oid", "") or "main")
        log.info("pushed update %s/%s → %s", lane, key[:16], revision[:10])
        return HfRef(self.repo, revision, remote)

    def pull_update_from_repo(
        self,
        repo: str,
        lane: str,
        round_index: int,
        hotkey: str,
        *,
        revision: str | None = None,
        expected_weights_bytes: int | None = None,
    ) -> Path | None:
        """Download one miner-hosted update (D1, V10) with allowlist, tight size cap, and revision pin."""
        from honmono.dt.constants import DT_MANIFEST_MAX_BYTES, DT_UPDATE_MAX_BYTES

        key = safe_hotkey(hotkey)
        remote = self._path("updates", lane, f"r{int(round_index)}", key)
        api = _api(self.token)
        want_weights = f"{remote}/{UPDATE_WEIGHTS}"
        want_manifest = f"{remote}/{UPDATE_MANIFEST}"
        max_weights = int(DT_UPDATE_MAX_BYTES)
        min_weights = 1
        if expected_weights_bytes is not None and int(expected_weights_bytes) > 0:
            # Review 5 Low: reject bloated blobs far larger than θ's safetensors size.
            max_weights = min(max_weights, int(int(expected_weights_bytes) * 1.25) + 65536)
            min_weights = max(1, int(int(expected_weights_bytes) * 0.5))
        size_limits = {
            want_weights: max_weights,
            want_manifest: int(DT_MANIFEST_MAX_BYTES),
        }

        # Pin revision and inspect sizes BEFORE downloading any bytes (V10).
        pinned_rev = (revision or "").strip() or None
        file_sizes: dict[str, int] = {}
        try:
            info = api.repo_info(
                repo, repo_type="model", revision=pinned_rev, files_metadata=True,
            )
            pinned_rev = str(getattr(info, "sha", "") or pinned_rev or "").strip() or None
            for sib in getattr(info, "siblings", None) or []:
                rname = str(getattr(sib, "rfilename", "") or "")
                if rname not in size_limits:
                    continue
                size = getattr(sib, "size", None)
                if size is None:
                    lfs = getattr(sib, "lfs", None)
                    size = getattr(lfs, "size", None) if lfs is not None else None
                if size is not None:
                    file_sizes[rname] = int(size)
                else:
                    file_sizes[rname] = -1
        except Exception:  # noqa: BLE001
            return None

        # Both model.safetensors and manifest.json must exist and fit size limits.
        if want_weights not in file_sizes or want_manifest not in file_sizes:
            return None
        for rname, limit in size_limits.items():
            sz = file_sizes.get(rname, -1)
            too_small = (rname == want_weights) and (sz < min_weights)
            if sz < 0 or sz > limit or too_small:
                log.warning(
                    "rejecting remote update %s/%s: %s size=%s limit=%s",
                    repo, key[:12], rname, sz, limit,
                )
                return None

        from huggingface_hub import hf_hub_download

        with tempfile.TemporaryDirectory(prefix="honmono-hf-miner-") as tmp:
            dest = Path(tmp) / "u"
            dest.mkdir()
            for rname, local_name in (
                (want_manifest, UPDATE_MANIFEST),
                (want_weights, UPDATE_WEIGHTS),
            ):
                dl_kwargs: dict[str, Any] = {
                    "repo_id": repo,
                    "filename": rname,
                    "token": self.token,
                }
                if pinned_rev:
                    dl_kwargs["revision"] = pinned_rev
                try:
                    downloaded = hf_hub_download(**dl_kwargs)
                except Exception:  # noqa: BLE001
                    return None
                local = dest / local_name
                shutil.copy2(downloaded, local)
                # Double-check on-disk size bounds after download as defense in depth.
                on_disk = local.stat().st_size
                if on_disk > size_limits[rname] or (rname == want_weights and on_disk < min_weights):
                    return None
            self.cache.put_update(lane, round_index, hotkey, dest)
        return self.cache._update_dir(lane, round_index, hotkey)  # noqa: SLF001

    def pull_updates(self, lane: str, round_index: int) -> list[Path]:
        """Fetch all updates for a round from HF into the local cache; return local paths."""
        api = _api(self.token)
        remote_base = self._path("updates", lane, f"r{int(round_index)}")
        try:
            files = api.list_repo_files(self.repo, repo_type="model")
        except Exception as exc:  # noqa: BLE001
            raise HfStoreError(f"cannot list {self.repo}: {exc}") from exc
        hotkeys = sorted({
            parts[0]
            for path in files
            if path.startswith(remote_base + "/")
            for parts in [path[len(remote_base) + 1:].split("/", 1)]
            if parts and parts[0]
        })
        out: list[Path] = []
        for key in hotkeys:
            remote = f"{remote_base}/{key}"
            with tempfile.TemporaryDirectory(prefix="honmono-hf-upd-") as tmp:
                dest = Path(tmp) / "u"
                dest.mkdir()
                try:
                    self._download_folder(api, remote, dest)
                except HfStoreError:
                    continue
                if not (dest / UPDATE_WEIGHTS).is_file():
                    continue
                self.cache.put_update(lane, round_index, key, dest)
                out.append(self.cache._update_dir(lane, round_index, key))  # noqa: SLF001
        return out

    def push_aggregate(self, lane: str, round_index: int, report: dict[str, Any]) -> HfRef:
        path = self.cache.put_aggregate(lane, round_index, report)
        remote = self._path("aggregates", lane, f"r{int(round_index)}")
        self.ensure_repo()
        api = _api(self.token)
        info = api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=f"{remote}/aggregate.json",
            repo_id=self.repo,
            commit_message=f"honmono dt aggregate {lane} r{round_index}",
        )
        revision = str(getattr(info, "oid", "") or "main")
        return HfRef(self.repo, revision, f"{remote}/aggregate.json")

    def push_receipt(
        self, lane: str, round_index: int, hotkey: str, receipt: dict[str, Any],
    ) -> HfRef:
        path = self.cache.put_receipt(lane, round_index, hotkey, receipt)
        key = safe_hotkey(hotkey)
        remote = self._path("aggregates", lane, f"r{int(round_index)}", "receipts")
        self.ensure_repo()
        api = _api(self.token)
        info = api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=f"{remote}/{key}.json",
            repo_id=self.repo,
            commit_message=f"honmono dt receipt {lane} r{round_index} {key[:12]}",
        )
        revision = str(getattr(info, "oid", "") or "main")
        return HfRef(self.repo, revision, f"{remote}/{key}.json")

    def pull_receipts(self, lane: str, round_index: int) -> list[dict[str, Any]]:
        """Fetch peer merge receipts into the local cache; return receipt dicts."""
        api = _api(self.token)
        remote = self._path("aggregates", lane, f"r{int(round_index)}", "receipts")
        try:
            files = api.list_repo_files(self.repo, repo_type="model")
        except Exception as exc:  # noqa: BLE001
            raise HfStoreError(f"cannot list {self.repo}: {exc}") from exc
        matched = [
            f for f in files
            if f.startswith(remote + "/") and f.endswith(".json")
        ]
        out: list[dict[str, Any]] = []
        for remote_file in matched:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(
                repo_id=self.repo, filename=remote_file, token=self.token,
            )
            data = json.loads(Path(downloaded).read_text(encoding="utf-8"))
            name = Path(remote_file).stem
            self.cache.put_receipt(lane, round_index, name, data)
            out.append(data)
        return out

    def pull_aggregate(self, lane: str, round_index: int) -> dict[str, Any] | None:
        _api(self.token)
        remote = self._path("aggregates", lane, f"r{int(round_index)}", "aggregate.json")
        try:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(
                repo_id=self.repo, filename=remote, token=self.token,
            )
        except Exception:  # noqa: BLE001
            return None
        data = json.loads(Path(downloaded).read_text(encoding="utf-8"))
        self.cache.put_aggregate(lane, round_index, data)
        return data

    def global_uri(self, lane: str, round_index: int, *, revision: str = "main") -> str:
        return HfRef(
            self.repo, revision, self._path("global", lane, f"r{int(round_index)}"),
        ).as_uri()

    def _download_folder(
        self,
        api: Any,
        remote_dir: str,
        dest: Path,
        *,
        allowed_files: dict[str, int] | None = None,
    ) -> None:
        from huggingface_hub import hf_hub_download

        try:
            files = api.list_repo_files(self.repo, repo_type="model")
        except Exception as exc:  # noqa: BLE001
            raise HfStoreError(str(exc)) from exc
        matched = [f for f in files if f == remote_dir or f.startswith(remote_dir + "/")]
        if not matched:
            raise HfStoreError(f"nothing at {self.repo}/{remote_dir}")
        dest_resolved = dest.resolve()
        for remote_file in matched:
            if remote_file.endswith("/"):
                continue
            rel = remote_file[len(remote_dir):].lstrip("/")
            if not rel or ".." in Path(rel).parts or Path(rel).is_absolute():
                continue
            if allowed_files is not None and rel not in allowed_files:
                continue
            local = (dest / rel).resolve()
            if dest_resolved not in local.parents and local != dest_resolved:
                continue
            local.parent.mkdir(parents=True, exist_ok=True)
            downloaded = hf_hub_download(
                repo_id=self.repo,
                filename=remote_file,
                token=self.token,
            )
            shutil.copy2(downloaded, local)
            if allowed_files is not None and local.stat().st_size > allowed_files[rel]:
                local.unlink(missing_ok=True)
                raise HfStoreError(f"{rel} exceeds max size {allowed_files[rel]}")

    def _latest_remote_round(self, api: Any, kind: str, lane: str) -> int | None:
        base = self._path(kind, lane) + "/"
        try:
            files = api.list_repo_files(self.repo, repo_type="model")
        except Exception:  # noqa: BLE001
            return None
        rounds: list[int] = []
        for path in files:
            if not path.startswith(base):
                continue
            rest = path[len(base):]
            if rest.startswith("r") and "/" in rest:
                head = rest.split("/", 1)[0]
                if head[1:].isdigit():
                    rounds.append(int(head[1:]))
        return max(rounds) if rounds else None


def maybe_hf_store(cache: FileStore | Path) -> HfDtStore | None:
    """Return an HfDtStore when ``HONMONO_DT_HF_REPO`` is set, else None."""
    if not DT_HF_REPO.strip():
        return None
    try:
        return HfDtStore(cache)
    except HfStoreError:
        return None
