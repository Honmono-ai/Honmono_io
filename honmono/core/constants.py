"""Every number the mechanism depends on, in one place.

Scoring and payout constants are deliberately NOT read from the environment:
two validators with different values would score the same competition
differently and lose consensus. Only the network and service URLs can be
overridden. Competition timing is not a constant at all: the owner announces
each competition's blocks on chain (honmono.core.competition).
"""

from __future__ import annotations

import os
from typing import Final


def _env_str(name: str, default: str) -> str:
    return os.environ.get(name, "").strip() or default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


# ---------------------------------------------------------------- versions
# RELEASE_VERSION moves with every release, bug fixes included.
# MECHANISM_VERSION moves only when admission, scoring or payout changes. It
# becomes the on chain weights version key, so the owner can force every
# validator onto new rules by raising the subnet's WeightsVersionKey.
RELEASE_VERSION: Final[str] = "0.2.0"
# 1.5.0 = live-chain signed receipts enforced (H1), float64 merge, peer-backed I1, mechanism-bound receipts.
MECHANISM_VERSION: Final[str] = "1.5.0"

# ---------------------------------------------------------------- network
# Assigned subnet ids (override with HONMONO_NETUID for the active network).
TESTNET_NETUID: Final[int] = 737
MAINNET_NETUID: Final[int] = 140
# 0 means "not set". Prefer scripts/set_network.sh or .env over hardcoding.
NETUID: Final[int] = _env_int("HONMONO_NETUID", 0)
NETWORK: Final[str] = _env_str("HONMONO_NETWORK", "test")
BLOCK_SECONDS: Final[int] = 12

# ---------------------------------------------------------------- competitions
# Defaults the owner tools use when announcing a competition; the announced
# blocks on chain are what validators follow.
DEFAULT_UPLOAD_BLOCKS: Final[int] = 1800  # deadline -> reveal
DEFAULT_SCORING_BLOCKS: Final[int] = 7200  # reveal -> end, about 24 h for CPU scoring
MIN_UPLOAD_BLOCKS: Final[int] = 300
MIN_SCORING_BLOCKS: Final[int] = 600

# ---------------------------------------------------------------- scoring (spec: "Scoring and rewards")
THRESHOLD: Final[float] = 0.5
SLICE_WEIGHTS: Final[dict[str, float]] = {"clean": 0.25, "damaged": 0.50, "unseen": 0.25}
DETECTION_WEIGHT: Final[float] = 0.75
LOCATION_WEIGHT: Final[float] = 0.15
SOURCE_WEIGHT: Final[float] = 0.10
BRIER_REFERENCE: Final[float] = 0.25
MASK_THRESHOLD: Final[float] = 0.5
# Linear: score *= max(0, 1 - false_alarm_rate / FALSE_ALARM_ZERO).
# Calling half of genuine pages forged removes the score. There is no step.
FALSE_ALARM_ZERO: Final[float] = 0.50
# Not in the spec: a model that fails on more than this share of items scores
# zero; below it, a failed item counts as an uninformative p_fake of 0.5.
MAX_FAILURE_SHARE: Final[float] = 0.01
FAILED_ITEM_P_FAKE: Final[float] = 0.5
SCORE_DIGITS: Final[int] = 6
# Later commits whose exam outputs match an earlier model this closely are copies (C2).
COPY_OUTPUT_CORR: Final[float] = 0.999
# Shared-mistake Jaccard: clones keep the same wrong pages; independent strong
# models rarely share errors even when they agree on easy pages (N3).
COPY_MISTAKE_JACCARD: Final[float] = 0.50
# Near-identical safetensors weights (one flipped bit / extra .py) are copies (C2).
# Cosine alone is not enough: tiny heads with one dominant tensor stay parallel
# after a real hyperparameter change, so relative L2 must also be tiny.
COPY_WEIGHT_COSINE: Final[float] = 0.999
COPY_WEIGHT_REL_L2: Final[float] = 1e-3
# A later model must beat every earlier *copy* by this absolute score margin (N3).
# Plain agreement above 0.95 no longer zeros honest models.
IMPROVEMENT_MARGIN: Final[float] = 0.01
# Soft copy gate for the improvement margin (shared-mistake Jaccard).
IMPROVEMENT_MISTAKE_GATE: Final[float] = 0.35
# Package scan subprocess caps — YAML/AST bombs die here, not in the validator (C1).
PACKAGE_CHECK_CPU_SECONDS: Final[int] = 60
PACKAGE_CHECK_MEMORY_BYTES: Final[int] = 1024 * 1024 * 1024
PACKAGE_CHECK_TIMEOUT_SECONDS: Final[float] = 90.0

# ---------------------------------------------------------------- payout
PAID_RANKS: Final[int] = 20
RANK_DECAY: Final[float] = 0.8
SMOOTHING_THIS: Final[float] = 0.7  # this competition's shares
SMOOTHING_PREVIOUS: Final[float] = 0.3  # the previous competition's shares
# One third each per the spec. An empty lane's share is folded into miners who scored (payable).
LANE_SHARES: Final[dict[str, float]] = {"scan": 1 / 3, "photo": 1 / 3, "digital": 1 / 3}
WEIGHT_DIGITS: Final[int] = 9

# ---------------------------------------------------------------- test sets
ITEMS_PER_LANE: Final[int] = 800
# Share of the scoring window reserved for downloads and weight setting.
SCORING_SAFETY: Final[float] = 0.65
# Seconds budgeted for loading one model. The page budget subtracts this.
LOAD_BUDGET_SECONDS: Final[float] = 180.0
# Warm-up is billed separately from load (H4); matches sandbox runner.
WARMUP_BUDGET_SECONDS: Final[float] = 300.0
# Soft speed band: p95 between limit and this multiple scales the score (H3).
SPEED_PENALTY_MULTIPLE: Final[float] = 2.0
# Minimum pages kept per lane after the window subset (H4).
MIN_EXAM_PAGES: Final[int] = 64
# Cap committed models counted into the page budget per lane (H4).
MAX_MODELS_PER_LANE: Final[int] = 128
REAL_SHARE: Final[float] = 0.5
UNSEEN_SHARE: Final[float] = 0.2
PARTIAL_SHARE: Final[float] = 0.4
DAMAGE_SHARE: Final[float] = 0.7
# Restart the sandbox every N pages so a model cannot hold the whole exam (H1).
SANDBOX_RESTART_EVERY: Final[int] = 32

# ---------------------------------------------------------------- chain
COMMITMENT_MAX_BYTES: Final[int] = 128
# The chain refuses weights more often than its rate limit, and a validator
# that stays silent past the activity cutoff goes inactive, so the keeper
# re-sends the current weights once per chain epoch (tempo).
WEIGHTS_MIN_GAP_BLOCKS: Final[int] = 100
WEIGHTS_REFRESH_BLOCKS: Final[int] = 360
KEEPER_SECONDS: Final[int] = 300
METAGRAPH_TTL_SECONDS: Final[int] = 300
CHAIN_ATTEMPTS: Final[int] = 4
CHAIN_BACKOFF_SECONDS: Final[float] = 2.0

# ---------------------------------------------------------------- services
TESTSET_URL: Final[str] = _env_str("HONMONO_TESTSET_URL", "")
REPORT_URL: Final[str] = _env_str("HONMONO_REPORT_URL", "")
SANDBOX_IMAGE: Final[str] = _env_str("HONMONO_SANDBOX_IMAGE", "ghcr.io/honmono-ai/sandbox:1")
# Optional digest pin (sha256:...). When set, DockerLauncher requires the image ref
# to include this digest so validators cannot drift on a mutable tag (H3).
SANDBOX_IMAGE_DIGEST: Final[str] = _env_str("HONMONO_SANDBOX_IMAGE_DIGEST", "")
# Fallback UID when a round pays nobody and the owner is not registered (M2).
# Prefer the owner's uid from the metagraph when it is present.
BURN_UID: Final[int] = 0
