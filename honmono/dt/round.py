"""One offline distributed-training round (init optional + score + aggregate)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from honmono.core.lanes import Lane
from honmono.dt.aggregate import AggregateResult, aggregate_updates
from honmono.dt.score import ContributionScore, score_update
from honmono.dt.state import init_global, load_global
from honmono.dt.train_local import synthetic_batches, train_local
from honmono.dt.update import load_update


@dataclass(frozen=True, slots=True)
class RoundReport:
    lane: str
    parent_digest: str
    next_digest: str
    scores: list[dict]
    used: list[str]
    dropped: list[str]
    payout_shares: dict[str, float]


def run_round(
    *,
    lane: Lane,
    global_dir: Path,
    miners_dir: Path,
    out: Path,
    holdout_batches: list | None = None,
    steps: int = 15,
    device: str = "cpu",
    seed: int = 0,
) -> RoundReport:
    """Train one synthetic miner per subfolder under ``miners_dir``, score, merge.

    For a real run, replace synthetic training with ``train_local`` on real pages.
    """
    if not (global_dir / "model.safetensors").is_file():
        init_global(lane, global_dir, round_index=0, seed=seed)
    global_state = load_global(global_dir)

    holdout = holdout_batches or synthetic_batches(lane, n=3, batch=2, size=64, seed=seed + 1)
    miners_dir.mkdir(parents=True, exist_ok=True)
    updates = []
    scores: list[ContributionScore] = []

    # If no miner folders yet, create two CPU miners with different seeds.
    existing = [p for p in miners_dir.iterdir() if p.is_dir()]
    if not existing:
        for i, name in enumerate(("miner-a", "miner-b")):
            path = miners_dir / name
            batches = synthetic_batches(lane, n=4, batch=2, size=64, seed=seed + 10 + i)
            upd = train_local(
                global_state, batches, out=path / "update",
                hotkey=name, steps=steps, device=device,
            )
            updates.append(upd)
    else:
        for path in sorted(existing):
            update_dir = path / "update" if (path / "update").is_dir() else path
            if not (update_dir / "model.safetensors").is_file():
                batches = synthetic_batches(lane, n=4, batch=2, size=64, seed=hash(path.name) % 10_000)
                train_local(
                    global_state, batches, out=update_dir,
                    hotkey=path.name, steps=steps, device=device,
                )
            updates.append(load_update(update_dir))

    for update in updates:
        scores.append(score_update(global_state, update, holdout, device=device))

    result: AggregateResult = aggregate_updates(global_state, updates, scores, out=out)
    report = RoundReport(
        lane=lane.value,
        parent_digest=global_state.digest,
        next_digest=result.next_global.digest,
        scores=[asdict(s) for s in scores],
        used=result.used,
        dropped=result.dropped,
        payout_shares=result.weights,
    )
    (out / "round_report.json").write_text(
        json.dumps(asdict(report), indent=2, sort_keys=True), encoding="utf-8",
    )
    return report
