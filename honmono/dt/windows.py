"""Block-tied DT windows: update, put, reveal, then validator score."""

from __future__ import annotations

from dataclasses import dataclass

from honmono.dt.constants import (
    DT_PUT_BLOCKS,
    DT_REVEAL_BLOCKS,
    DT_UPDATE_BLOCKS,
    DT_WINDOW_BLOCKS,
)


@dataclass(frozen=True, slots=True)
class WindowConfig:
    window_blocks: int = DT_WINDOW_BLOCKS
    put_blocks: int = DT_PUT_BLOCKS
    update_blocks: int = DT_UPDATE_BLOCKS
    reveal_blocks: int = DT_REVEAL_BLOCKS

    def __post_init__(self) -> None:
        if self.window_blocks <= 0:
            raise ValueError("window_blocks must be positive")
        if self.update_blocks < 0 or self.reveal_blocks < 0:
            raise ValueError("update_blocks and reveal_blocks cannot be negative")
        if self.put_blocks <= 0:
            raise ValueError("put_blocks must be positive")
        used = self.update_blocks + self.put_blocks + self.reveal_blocks
        if used >= self.window_blocks:
            raise ValueError("update + put + reveal must leave a score phase")


def window_index(block: int, cfg: WindowConfig) -> int:
    return int(block) // cfg.window_blocks


def window_start(index: int, cfg: WindowConfig) -> int:
    return int(index) * cfg.window_blocks


def _offset(block: int, cfg: WindowConfig) -> int:
    return int(block) - window_start(window_index(block, cfg), cfg)


def update_end(index: int, cfg: WindowConfig) -> int:
    """Exclusive end block of the miner rebase phase."""
    return window_start(index, cfg) + cfg.update_blocks


def put_deadline(index: int, cfg: WindowConfig) -> int:
    """Exclusive end block of the put phase for ``index``."""
    return update_end(index, cfg) + cfg.put_blocks


def reveal_deadline(index: int, cfg: WindowConfig) -> int:
    """Exclusive end block of the miner submit/reveal phase."""
    return put_deadline(index, cfg) + cfg.reveal_blocks


def in_update_phase(block: int, cfg: WindowConfig) -> bool:
    off = _offset(block, cfg)
    return 0 <= off < cfg.update_blocks


def in_put_phase(block: int, cfg: WindowConfig) -> bool:
    off = _offset(block, cfg)
    return cfg.update_blocks <= off < cfg.update_blocks + cfg.put_blocks


def in_reveal_phase(block: int, cfg: WindowConfig) -> bool:
    off = _offset(block, cfg)
    put_end = cfg.update_blocks + cfg.put_blocks
    return put_end <= off < put_end + cfg.reveal_blocks


def score_phase(block: int, cfg: WindowConfig) -> bool:
    """True after reveal closes and before the next window starts."""
    off = _offset(block, cfg)
    return cfg.update_blocks + cfg.put_blocks + cfg.reveal_blocks <= off < cfg.window_blocks


def sync_phase(block: int, cfg: WindowConfig) -> bool:
    """Validator score phase. Kept as the historical sync-phase name."""
    return score_phase(block, cfg)


def in_sync_phase(block: int, cfg: WindowConfig) -> bool:
    """Alias for ``sync_phase`` (matches ``in_put_phase`` naming)."""
    return sync_phase(block, cfg)


def in_submit_phase(block: int, cfg: WindowConfig) -> bool:
    """Miners upload committed bytes here. Short test windows reuse the score phase."""
    if cfg.reveal_blocks > 0:
        return in_reveal_phase(block, cfg)
    return score_phase(block, cfg)
