"""Distributed-training knobs (mechanism 1.5.0-dt)."""

from __future__ import annotations

import os
from typing import Final


def _env(name: str, default: str) -> str:
    return os.environ.get(name, "").strip() or default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


# Product path is always distributed training (exam code removed).
#
# HARD CAPS (product-fixed — not optional knobs for miners):
#   One Δ per hotkey per lane per put window; top 10 paid.
#   Architecture is fixed — not multi-model.
# See docs/miner_caps.md.
TRAINING_MODE: Final[str] = "distributed"
DT_DEVICE: Final[str] = _env("HONMONO_DT_DEVICE", "cpu").lower()
# Canonical backbone: starter | doc_forensic (ADCD-inspired ConvNeXt).
# Default starter keeps CI/CPU golden tests stable; e2e sets doc_forensic.
# Architecture is fixed per deployment — not multi-model / not per-miner choice.
# Production default: doc_forensic. CI/golden may set HONMONO_DT_BACKBONE=starter.
DT_BACKBONE: Final[str] = _env("HONMONO_DT_BACKBONE", "doc_forensic").lower()
DT_DOC_VARIANT: Final[str] = _env("HONMONO_DT_DOC_VARIANT", "convnext_atto")
DT_DOC_PRETRAINED: Final[str] = _env("HONMONO_DT_DOC_PRETRAINED", "1").lower()
# Live miner local SGD steps for the single train in each put window.
DT_MINER_STEPS: Final[int] = max(1, _env_int("HONMONO_DT_MINER_STEPS", 40))

# Step size when scoring: Score = L(θ) − L(θ + β·Δ) where Δ = θ_local − θ_global.
DT_SCORE_BETA: Final[float] = _env_float("HONMONO_DT_SCORE_BETA", 0.25)
# Blend MCC improvement into the paid score (aligns payout with product gate).
DT_SCORE_MCC_WEIGHT: Final[float] = _env_float("HONMONO_DT_SCORE_MCC_WEIGHT", 0.5)
# Mask-head improvement on pages that ship a true mask (D15).
DT_SCORE_MASK_WEIGHT: Final[float] = _env_float("HONMONO_DT_SCORE_MASK_WEIGHT", 0.25)
# Clip each update's L2 before averaging (poison / explosion guard).
DT_CLIP_NORM: Final[float] = _env_float("HONMONO_DT_CLIP_NORM", 10.0)
# Scale each Δ by median L2 before clip (Covenant-style relative norm).
DT_MEDIAN_SCALE: Final[str] = _env("HONMONO_DT_MEDIAN_SCALE", "1").lower()
# Learning rate applied to aggregated delta when forming θ_{t+1}.
DT_AGG_LR: Final[float] = _env_float("HONMONO_DT_AGG_LR", 1.0)
# Power for score→weight (Templar-style emphasis on strong contributors).
DT_POWER: Final[float] = _env_float("HONMONO_DT_POWER", 2.0)
# Only the top-N positive contributors are paid and merged into θ each window.
# HARD CAP: top 10 paid (product default).
DT_PAID_TOP: Final[int] = _env_int("HONMONO_DT_PAID_TOP", 10)
# One paying hotkey per coldkey (anti-Sybil).
DT_ONE_PER_COLDKEY: Final[str] = _env("HONMONO_DT_ONE_PER_COLDKEY", "1").lower()
# Near-clone pairwise & subspace cosine thresholds for anti-copy (V9).
# Subspace threshold 0.965 stays above sqrt(DT_DUP_COSINE) (~0.949) so correlated honest
# updates sharing a gradient direction (pairwise <= 0.89) pass while exact and noisy linear
# blends (up to ~25% orthogonal noise) are blocked. Calibrate on live updates via env.
DT_DUP_COSINE: Final[float] = _env_float("HONMONO_DT_DUP_COSINE", 0.90)
DT_DUP_SUBSPACE_COSINE: Final[float] = _env_float("HONMONO_DT_DUP_SUBSPACE_COSINE", 0.965)

# IOTA / SN9 tempo is 360 blocks (~72 min). One Honmono DT window matches that tempo.
# Phases: miners rebase, then train+commit, then submit bytes, then validators score.
DT_WINDOW_BLOCKS: Final[int] = _env_int("HONMONO_DT_WINDOW_BLOCKS", 360)
DT_UPDATE_BLOCKS: Final[int] = _env_int("HONMONO_DT_UPDATE_BLOCKS", 60)
DT_PUT_BLOCKS: Final[int] = _env_int("HONMONO_DT_PUT_BLOCKS", 180)
DT_REVEAL_BLOCKS: Final[int] = _env_int("HONMONO_DT_REVEAL_BLOCKS", 60)

# Gauntlet knobs
DT_SYNC_SAMPLE_KEYS: Final[int] = _env_int("HONMONO_DT_SYNC_SAMPLE_KEYS", 8)
# Require miner sync_sample; missing sample → bad sync (not free pass).
# Digest match is the sync gate; sampled-weight check is off (D8).
DT_REQUIRE_SYNC_SAMPLE: Final[str] = _env("HONMONO_DT_REQUIRE_SYNC_SAMPLE", "0").lower()
DT_BINARY_MA_ALPHA: Final[float] = _env_float("HONMONO_DT_BINARY_MA_ALPHA", 0.3)
DT_SLASH_MISS: Final[float] = _env_float("HONMONO_DT_SLASH_MISS", 0.75)
DT_SLASH_INACTIVE: Final[float] = _env_float("HONMONO_DT_SLASH_INACTIVE", 0.25)
# Optional peer subsample for scoring cost (0 = score all).
DT_EVAL_SUBSAMPLE: Final[int] = _env_int("HONMONO_DT_EVAL_SUBSAMPLE", 0)
# Parallel worker threads for pulling committed miner updates from Hugging Face.
DT_DOWNLOAD_WORKERS: Final[int] = max(1, min(32, _env_int("HONMONO_DT_DOWNLOAD_WORKERS", 8)))
# MCC drop allowed before rejecting a global candidate.
DT_REGRESSION_EPS: Final[float] = _env_float("HONMONO_DT_REGRESSION_EPS", 0.05)
# Trim fraction per side when aggregating (0 = keep all capped top-K paid updates; Review 6 Low).
DT_TRIM_FRACTION: Final[float] = _env_float("HONMONO_DT_TRIM_FRACTION", 0.0)

# Canonical Hugging Face repo for shared θ + updates (public: honmonolabo/monodetector).
DT_HF_REPO: Final[str] = _env("HONMONO_DT_HF_REPO", "")
DT_HF_TOKEN: Final[str] = _env("HONMONO_DT_HF_TOKEN", "") or _env("HF_TOKEN", "")
DT_HF_PRIVATE: Final[str] = _env("HONMONO_DT_HF_PRIVATE", "0").lower()
DT_HF_PREFIX: Final[str] = _env("HONMONO_DT_HF_PREFIX", "dt")
# Miners host updates on their own repo (D1). Empty → local FileStore only.
DT_MINER_HF_REPO: Final[str] = _env("HONMONO_DT_MINER_HF_REPO", "")
DT_MINER_HF_TOKEN: Final[str] = _env("HONMONO_DT_MINER_HF_TOKEN", "") or _env("HF_TOKEN", "")

# Owner-sealed holdout (validators only — never assign to miners).
DT_HOLDOUT_ROOT: Final[str] = _env("HONMONO_DT_HOLDOUT_ROOT", "")
DT_HOLDOUT_SECRET: Final[str] = _env("HONMONO_DT_HOLDOUT_SECRET", "")
DT_HOLDOUT_N: Final[int] = _env_int("HONMONO_DT_HOLDOUT_N", 256)
DT_HOLDOUT_SIZE: Final[int] = _env_int("HONMONO_DT_HOLDOUT_SIZE", 512)
DT_UPDATE_MAX_BYTES: Final[int] = _env_int("HONMONO_DT_UPDATE_MAX_BYTES", 512 * 1024 * 1024)
DT_MANIFEST_MAX_BYTES: Final[int] = _env_int("HONMONO_DT_MANIFEST_MAX_BYTES", 64 * 1024)
DT_SCORE_DECIMALS: Final[int] = _env_int("HONMONO_DT_SCORE_DECIMALS", 4)
# Threads for CPU eval (V8): >1 is safe because V2 agrees on rounded scores.
DT_EVAL_THREADS: Final[int] = max(
    1, _env_int("HONMONO_DT_EVAL_THREADS", min(4, os.cpu_count() or 1)),
)
# Proof-of-compute sizing & soft-weight floor (V7: matches 512px training resolution).
# Default 16 batches (8 per dataset & group = 32 pages) gives high honest pass rate
# while driving wrong-label pass rate to 0%.
DT_POC_SIZE: Final[int] = max(64, _env_int("HONMONO_DT_POC_SIZE", 512))
DT_POC_BATCHES: Final[int] = max(1, _env_int("HONMONO_DT_POC_BATCHES", 16))
DT_POC_FLOOR: Final[float] = max(0.0, min(1.0, _env_float("HONMONO_DT_POC_FLOOR", 0.25)))
# Quorum stake fraction, active-reporting lookback, floor, and finalization margin (V2/F3).
DT_QUORUM_STAKE_FRACTION: Final[float] = _env_float("HONMONO_DT_QUORUM_STAKE_FRACTION", 0.5)
DT_MIN_QUORUM_STAKE_FRACTION: Final[float] = _env_float("HONMONO_DT_MIN_QUORUM_STAKE_FRACTION", 0.20)
DT_ACTIVE_VALIDATOR_LOOKBACK_WINDOWS: Final[int] = max(
    1, _env_int("HONMONO_DT_ACTIVE_VALIDATOR_LOOKBACK", 6),
)
DT_CONSENSUS_FINALIZE_BLOCKS: Final[int] = max(1, _env_int("HONMONO_DT_CONSENSUS_FINALIZE_BLOCKS", 10))
# Max consecutive missing_global ticks before a lane burns its own third instead of stalling all lanes (G3).
DT_MISSING_GLOBAL_MAX_TICKS: Final[int] = max(1, _env_int("HONMONO_DT_MISSING_GLOBAL_MAX_TICKS", 3))
# Max consecutive global_pending_mismatch refusals before dropping a stale local pending merge (H2).
DT_PENDING_MISMATCH_MAX_STRIKES: Final[int] = max(
    1, _env_int("HONMONO_DT_PENDING_MISMATCH_MAX_STRIKES", 3),
)
# Disk hygiene: keep only the last N rounds of updates/aggregates/work dirs (Review 5 Low).
DT_KEEP_ROUNDS: Final[int] = max(1, _env_int("HONMONO_DT_KEEP_ROUNDS", 3))
# Tolerance when verifying a synced global θ against a validator's own local pending merge (F2).
DT_GLOBAL_VERIFY_ATOL: Final[float] = _env_float("HONMONO_DT_GLOBAL_VERIFY_ATOL", 1e-4)
# Quota-safe miner commit cadence (V3: <=31 commits/epoch on Bittensor).
DT_MIN_COMMIT_INTERVAL_BLOCKS: Final[int] = max(1, _env_int("HONMONO_DT_MIN_COMMIT_INTERVAL_BLOCKS", 30))
DT_FINAL_COMMIT_BLOCKS: Final[int] = max(1, _env_int("HONMONO_DT_FINAL_COMMIT_BLOCKS", 15))
# Safety buffer before put deadline so late commits never overwrite the last good slot (F2).
DT_COMMIT_SAFETY_MARGIN_BLOCKS: Final[int] = max(
    1, _env_int("HONMONO_DT_COMMIT_SAFETY_MARGIN_BLOCKS", 4),
)
# Hard bound on plausible per-window contribution scores to reject rogue outliers (F1/Issue 4).
# Coin-flip → perfect detector is ~1.2 before mask credit; 1.5 leaves headroom without 5.0 abuse.
DT_MAX_PLAUSIBLE_SCORE: Final[float] = _env_float("HONMONO_DT_MAX_PLAUSIBLE_SCORE", 1.5)
# Cap any single validator's effective stake share in the median when >=3 validators report (Issue 4).
DT_MAX_VALIDATOR_STAKE_SHARE: Final[float] = max(
    0.1, min(0.49, _env_float("HONMONO_DT_MAX_VALIDATOR_STAKE_SHARE", 0.45)),
)
# Max score spread from the capped median required for rough validator agreement (Issue 4).
DT_SCORE_DISAGREEMENT_CAP: Final[float] = max(
    0.05, _env_float("HONMONO_DT_SCORE_DISAGREEMENT_CAP", 0.35),
)
# Synthetic holdout only when explicitly enabled (CI / offline demos).
DT_ALLOW_SYNTHETIC_HOLDOUT: Final[str] = _env("HONMONO_DT_ALLOW_SYNTHETIC", "0").lower()
# ≥1 agreeing validator receipts before HF publish + set_weights.
# Default 2 for multi-validator safety; solo testnet: HONMONO_DT_MERGE_QUORUM=1.
DT_MERGE_QUORUM: Final[int] = max(1, _env_int("HONMONO_DT_MERGE_QUORUM", 2))
# When API sync is configured but fetch fails with no cache → lock (allow+empty).
DT_ALLOWLIST_FAIL_CLOSED: Final[str] = _env("HONMONO_DT_ALLOWLIST_FAIL_CLOSED", "1").lower()
# Require miners to train on ALL required datasets for their chosen lane; incomplete
# submissions are rejected before model evaluation and receive zero rewards.
DT_REQUIRE_ALL_LANE_DATASETS: Final[str] = _env("HONMONO_DT_REQUIRE_ALL_LANE_DATASETS", "1").lower()
# Minimum capacity & anti-gaming gates (pre-evaluation + holdout quality):
# - DT_MIN_DELTA_NORM: rejects zero / no-op micro-deltas before evaluation.
# - DT_MIN_ACTIVE_PARAM_FRACTION: >=50% of trainable layers must be updated (blocks frozen-backbone / head-only gaming).
# - DT_MIN_TRAIN_STEPS: minimum SGD steps declared per window.
# - DT_MAX_FA_INCREASE: max allowed False Alarm Rate jump on holdout (protects authentic docs).
# - DT_MAX_BAL_ACC_DROP: max allowed Balanced Accuracy drop on holdout (blocks all-forged/all-auth gaming).
# - DT_MIN_SCORE_GAIN: minimum positive gain required to earn rewards (blocks random noise ticks).
DT_MIN_DELTA_NORM: Final[float] = max(0.0, _env_float("HONMONO_DT_MIN_DELTA_NORM", 1e-4))
DT_MIN_ACTIVE_PARAM_FRACTION: Final[float] = max(
    0.0, min(1.0, _env_float("HONMONO_DT_MIN_ACTIVE_PARAM_FRACTION", 0.50)),
)
# Max fraction of total delta L2^2 energy allowed in the top 2 parameter tensors
# (defeats frozen-backbone head-only training + Gaussian noise sprinkling).
DT_MAX_TOP2_LAYER_ENERGY: Final[float] = max(
    0.1, min(1.0, _env_float("HONMONO_DT_MAX_TOP2_LAYER_ENERGY", 0.85)),
)
# Number of prior rounds of winning updates checked for cross-round replay attacks.
DT_REPLAY_LOOKBACK_ROUNDS: Final[int] = max(1, _env_int("HONMONO_DT_REPLAY_LOOKBACK_ROUNDS", 5))
DT_MIN_TRAIN_STEPS: Final[int] = max(1, _env_int("HONMONO_DT_MIN_TRAIN_STEPS", 20))
DT_MAX_FA_INCREASE: Final[float] = max(0.0, _env_float("HONMONO_DT_MAX_FA_INCREASE", 0.03))
DT_MAX_BAL_ACC_DROP: Final[float] = max(0.0, _env_float("HONMONO_DT_MAX_BAL_ACC_DROP", 0.01))
DT_MIN_SCORE_GAIN: Final[float] = max(0.0, _env_float("HONMONO_DT_MIN_SCORE_GAIN", 1e-4))

GLOBAL_WEIGHTS: Final[str] = "model.safetensors"
GLOBAL_META: Final[str] = "global.json"
UPDATE_MANIFEST: Final[str] = "manifest.json"
UPDATE_WEIGHTS: Final[str] = "model.safetensors"
DIGEST_FILE: Final[str] = "digest"

MECHANISM_DT: Final[str] = "1.5.0-dt"


def scoring_params_digest() -> str:
    """Canonical SHA-256 fingerprint of all scoring, penalty, quorum, and holdout knobs (Issue 9)."""
    import hashlib
    import json

    params = {
        "mechanism": MECHANISM_DT,
        "score_beta": round(float(DT_SCORE_BETA), 8),
        "score_mcc_weight": round(float(DT_SCORE_MCC_WEIGHT), 8),
        "score_mask_weight": round(float(DT_SCORE_MASK_WEIGHT), 8),
        "clip_norm": round(float(DT_CLIP_NORM), 8),
        "median_scale": str(DT_MEDIAN_SCALE).lower() in {"1", "true", "yes", "on"},
        "agg_lr": round(float(DT_AGG_LR), 8),
        "power": round(float(DT_POWER), 8),
        "paid_top": int(DT_PAID_TOP),
        "one_per_coldkey": str(DT_ONE_PER_COLDKEY).lower() in {"1", "true", "yes", "on"},
        "dup_cosine": round(float(DT_DUP_COSINE), 8),
        "dup_subspace_cosine": round(float(DT_DUP_SUBSPACE_COSINE), 8),
        "regression_eps": round(float(DT_REGRESSION_EPS), 8),
        "score_decimals": int(DT_SCORE_DECIMALS),
        "poc_floor": round(float(DT_POC_FLOOR), 8),
        "max_plausible_score": round(float(DT_MAX_PLAUSIBLE_SCORE), 8),
        "max_validator_stake_share": round(float(DT_MAX_VALIDATOR_STAKE_SHARE), 8),
        "score_disagreement_cap": round(float(DT_SCORE_DISAGREEMENT_CAP), 8),
        "binary_ma_alpha": round(float(DT_BINARY_MA_ALPHA), 8),
        "slash_miss": round(float(DT_SLASH_MISS), 8),
        "slash_inactive": round(float(DT_SLASH_INACTIVE), 8),
        "merge_quorum": int(DT_MERGE_QUORUM),
        "quorum_stake_fraction": round(float(DT_QUORUM_STAKE_FRACTION), 8),
        "min_quorum_stake_fraction": round(float(DT_MIN_QUORUM_STAKE_FRACTION), 8),
        "holdout_n": int(DT_HOLDOUT_N),
        "holdout_size": int(DT_HOLDOUT_SIZE),
        "eval_subsample": int(DT_EVAL_SUBSAMPLE),
        "require_all_lane_datasets": str(DT_REQUIRE_ALL_LANE_DATASETS).lower()
        in {"1", "true", "yes", "on"},
        "min_delta_norm": round(float(DT_MIN_DELTA_NORM), 8),
        "min_active_param_fraction": round(float(DT_MIN_ACTIVE_PARAM_FRACTION), 8),
        "max_top2_layer_energy": round(float(DT_MAX_TOP2_LAYER_ENERGY), 8),
        "replay_lookback_rounds": int(DT_REPLAY_LOOKBACK_ROUNDS),
        "min_train_steps": int(DT_MIN_TRAIN_STEPS),
        "max_fa_increase": round(float(DT_MAX_FA_INCREASE), 8),
        "max_bal_acc_drop": round(float(DT_MAX_BAL_ACC_DROP), 8),
        "min_score_gain": round(float(DT_MIN_SCORE_GAIN), 8),
    }
    raw = json.dumps(params, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:32]
