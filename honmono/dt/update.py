"""Miner weight updates against a global checkpoint."""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from honmono.dt.constants import (
    DT_SYNC_SAMPLE_KEYS,
    DT_UPDATE_MAX_BYTES,
    UPDATE_MANIFEST,
    UPDATE_WEIGHTS,
)
from honmono.dt.state import GlobalState


@dataclass(frozen=True, slots=True)
class UpdateManifest:
    hotkey: str
    lane: str
    round_index: int
    global_digest: str
    kind: str  # delta | full
    data_shard_id: int | None = None
    sync_sample: list[float] | None = None
    datasets: tuple[str, ...] | None = None
    dataset_counts: dict[str, int] | None = None
    dataset_fingerprints: dict[str, str] | None = None
    train_steps: int | None = None
    effective_samples: int | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "hotkey": self.hotkey,
            "lane": self.lane,
            "round": self.round_index,
            "global_digest": self.global_digest,
            "kind": self.kind,
        }
        if self.data_shard_id is not None:
            payload["data_shard_id"] = int(self.data_shard_id)
        if self.sync_sample is not None:
            payload["sync_sample"] = [float(x) for x in self.sync_sample]
        if self.datasets is not None:
            payload["datasets"] = sorted({str(d).strip() for d in self.datasets if str(d).strip()})
        if self.dataset_counts is not None:
            payload["dataset_counts"] = {
                str(k).strip(): int(v)
                for k, v in sorted(self.dataset_counts.items())
                if str(k).strip()
            }
        if self.dataset_fingerprints is not None:
            payload["dataset_fingerprints"] = {
                str(k).strip(): str(v).strip()
                for k, v in sorted(self.dataset_fingerprints.items())
                if str(k).strip() and str(v).strip()
            }
        if self.train_steps is not None:
            payload["train_steps"] = int(self.train_steps)
        if self.effective_samples is not None:
            payload["effective_samples"] = int(self.effective_samples)
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UpdateManifest:
        shard_raw = data.get("data_shard_id")
        sample_raw = data.get("sync_sample")
        sync_sample: list[float] | None = None
        if sample_raw is not None:
            sync_sample = [float(x) for x in sample_raw]
        datasets_raw = data.get("datasets")
        datasets: tuple[str, ...] | None = None
        if isinstance(datasets_raw, (list, tuple)):
            datasets = tuple(sorted({str(d).strip() for d in datasets_raw if str(d).strip()}))
        counts_raw = data.get("dataset_counts")
        dataset_counts: dict[str, int] | None = None
        if isinstance(counts_raw, dict):
            dataset_counts = {
                str(k).strip(): int(v)
                for k, v in sorted(counts_raw.items())
                if str(k).strip()
            }
        fp_raw = data.get("dataset_fingerprints")
        dataset_fingerprints: dict[str, str] | None = None
        if isinstance(fp_raw, dict):
            dataset_fingerprints = {
                str(k).strip(): str(v).strip()
                for k, v in sorted(fp_raw.items())
                if str(k).strip() and str(v).strip()
            }
        steps_raw = data.get("train_steps")
        eff_raw = data.get("effective_samples")
        return cls(
            hotkey=str(data.get("hotkey") or ""),
            lane=str(data.get("lane") or ""),
            round_index=int(data.get("round") or 0),
            global_digest=str(data.get("global_digest") or ""),
            kind=str(data.get("kind") or "delta"),
            data_shard_id=None if shard_raw is None else int(shard_raw),
            sync_sample=sync_sample,
            datasets=datasets,
            dataset_counts=dataset_counts,
            dataset_fingerprints=dataset_fingerprints,
            train_steps=None if steps_raw is None else int(steps_raw),
            effective_samples=None if eff_raw is None else int(eff_raw),
        )


@dataclass(frozen=True, slots=True)
class WeightUpdate:
    manifest: UpdateManifest
    tensors: dict[str, torch.Tensor]

    def as_delta(self, global_state: GlobalState) -> dict[str, torch.Tensor]:
        if self.manifest.kind == "delta":
            missing = [k for k in global_state.weights if k not in self.tensors]
            if missing:
                raise ValueError(f"delta missing keys: {missing[:8]}")
            unexpected = [k for k in self.tensors if k not in global_state.weights]
            if unexpected:
                raise ValueError(f"delta unexpected keys: {unexpected[:8]}")
            out: dict[str, torch.Tensor] = {}
            for key, base in global_state.weights.items():
                tensor = self.tensors[key].detach().cpu().float()
                if tuple(tensor.shape) != tuple(base.shape):
                    raise ValueError(
                        f"delta shape mismatch for {key}: {tuple(tensor.shape)} vs {tuple(base.shape)}"
                    )
                if not torch.isfinite(tensor).all():
                    raise ValueError(f"non-finite delta for {key}")
                out[key] = tensor.contiguous()
            return out
        if self.manifest.kind != "full":
            raise ValueError(f"unknown update kind {self.manifest.kind!r}")
        delta = {}
        for key, base in global_state.weights.items():
            if key not in self.tensors:
                raise ValueError(f"full update missing key {key}")
            piece = (self.tensors[key].float() - base.float()).cpu()
            if not torch.isfinite(piece).all():
                raise ValueError(f"non-finite full update for {key}")
            delta[key] = piece
        return delta


def delta_from_local(global_state: GlobalState, local: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if set(local) != set(global_state.weights):
        raise ValueError("local weights keys must match the global checkpoint")
    return {
        key: (local[key].float() - global_state.weights[key].float()).cpu().contiguous()
        for key in global_state.weights
    }


def build_sync_sample(
    weights: dict[str, torch.Tensor],
    *,
    sample_keys: int | None = None,
    seed: int = 0,
) -> list[float]:
    """Flat floats from local θ' for validator sync_score (must stay near global θ)."""
    keys = sorted(weights)
    if not keys:
        return []
    n = DT_SYNC_SAMPLE_KEYS if sample_keys is None else max(1, int(sample_keys))
    rng = random.Random(int(seed))
    chosen = keys if len(keys) <= n else rng.sample(keys, n)
    sample: list[float] = []
    for key in chosen:
        flat = weights[key].detach().cpu().float().flatten()
        if flat.numel():
            sample.append(float(flat[0].item()))
    return sample


def save_delta_update(
    dest: Path,
    *,
    global_state: GlobalState,
    local: dict[str, torch.Tensor],
    hotkey: str,
    datasets: Sequence[str] | None = None,
    dataset_counts: dict[str, int] | None = None,
    dataset_fingerprints: dict[str, str] | None = None,
    train_steps: int | None = None,
    effective_samples: int | None = None,
) -> WeightUpdate:
    dest.mkdir(parents=True, exist_ok=True)
    tensors = delta_from_local(global_state, local)
    ds_tuple: tuple[str, ...] | None = None
    if datasets is not None:
        ds_tuple = tuple(sorted({str(d).strip() for d in datasets if str(d).strip()}))
    manifest = UpdateManifest(
        hotkey=hotkey,
        lane=global_state.lane.value,
        round_index=global_state.round_index,
        global_digest=global_state.digest,
        kind="delta",
        sync_sample=build_sync_sample(local, seed=global_state.round_index),
        datasets=ds_tuple,
        dataset_counts=dict(dataset_counts) if dataset_counts is not None else None,
        dataset_fingerprints=(
            dict(dataset_fingerprints) if dataset_fingerprints is not None else None
        ),
        train_steps=None if train_steps is None else int(train_steps),
        effective_samples=None if effective_samples is None else int(effective_samples),
    )
    save_file(tensors, str(dest / UPDATE_WEIGHTS))
    (dest / UPDATE_MANIFEST).write_text(
        json.dumps(manifest.to_dict(), indent=2, sort_keys=True), encoding="utf-8",
    )
    return WeightUpdate(manifest, tensors)


def compute_update_digest(root: Path, *, require_manifest: bool = True) -> str:
    """SHA-256 binding both ``model.safetensors`` and canonical ``manifest.json`` (V1)."""
    from honmono.core.hashing import canonical_json, sha256_bytes, sha256_file

    weights_path = Path(root) / UPDATE_WEIGHTS
    if not weights_path.is_file():
        raise FileNotFoundError(f"missing {UPDATE_WEIGHTS} in {root}")
    weights_sha = sha256_file(weights_path)
    manifest_path = Path(root) / UPDATE_MANIFEST
    if not manifest_path.is_file():
        if require_manifest:
            raise FileNotFoundError(f"missing {UPDATE_MANIFEST} in {root}")
        return weights_sha
    manifest = UpdateManifest.from_dict(json.loads(manifest_path.read_text(encoding="utf-8")))
    manifest_sha = sha256_bytes(canonical_json(manifest.to_dict()))
    return sha256_bytes(f"{weights_sha}:{manifest_sha}".encode())


def load_update(root: Path) -> WeightUpdate:
    weights_path = root / UPDATE_WEIGHTS
    size = weights_path.stat().st_size if weights_path.is_file() else 0
    if size > int(DT_UPDATE_MAX_BYTES):
        raise ValueError(f"update exceeds {DT_UPDATE_MAX_BYTES} bytes ({size})")
    tensors = load_file(str(weights_path))
    for key, tensor in tensors.items():
        if not torch.isfinite(tensor.float()).all():
            raise ValueError(f"non-finite tensor {key}")
    manifest = UpdateManifest.from_dict(
        json.loads((root / UPDATE_MANIFEST).read_text(encoding="utf-8"))
    )
    return WeightUpdate(manifest, tensors)
