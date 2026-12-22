#!/usr/bin/env python3
"""End-to-end DT: real corpora → miner train/submit → validator merge/publish."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

# Prefer repo root on sys.path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("/tmp/honmono-corpora"))
    parser.add_argument("--store", type=Path, default=Path("/tmp/honmono-e2e-pipeline"))
    parser.add_argument("--lane", default="scan")
    parser.add_argument("--backbone", default="doc_forensic")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Explicitly delete an existing --store directory before running",
    )
    args = parser.parse_args()

    os.environ["HONMONO_DATA_ROOT"] = str(args.data_root)
    os.environ["HONMONO_DT_BACKBONE"] = args.backbone
    os.environ["HONMONO_DT_REQUIRE_REAL_DATA"] = "1"
    os.environ.setdefault("HONMONO_DT_DOC_PRETRAINED", "0")

    from honmono.core.lanes import Lane
    from honmono.dt.data import batches_from_items, training_batches_for_miner
    from honmono.dt.datasets import Split, load_mixed, status_report
    from honmono.dt.materialize import materialize_serving_package
    from honmono.dt.miner_loop import run_miner_window
    from honmono.dt.state import init_global, load_global
    from honmono.dt.store import FileStore
    from honmono.dt.validator_loop import run_validator_window
    from honmono.dt.windows import WindowConfig

    lane = Lane.parse(args.lane)
    report = status_report()
    if not report["available"]:
        print("ERROR: no corpora mounted; run scripts/make_fixture_corpora.py first", file=sys.stderr)
        return 2

    if args.store.exists():
        if not args.clean:
            print(
                f"ERROR: --store {args.store} already exists; pass --clean to overwrite it",
                file=sys.stderr,
            )
            return 2
        import shutil

        shutil.rmtree(args.store)
    store = FileStore(args.store)
    seed = args.store / "_seed"
    g0 = init_global(lane, seed, seed=7)
    store.put_global(lane.value, 0, seed)

    # Holdout from real test/val mix
    holdout_items = [s.to_train_item() for s in load_mixed(lane=lane, split=Split.TEST)]
    if not holdout_items:
        holdout_items = [s.to_train_item() for s in load_mixed(lane=lane, split=Split.TRAIN)][:2]
    holdout = batches_from_items(holdout_items, batch_size=2, size=args.size, seed=99)
    if not holdout:
        print("ERROR: could not load holdout batches", file=sys.stderr)
        return 3

    train_batches = training_batches_for_miner(
        lane, uid=2, round_index=0, batch_size=2, size=args.size, allow_synthetic=False,
    )
    cfg = WindowConfig(window_blocks=20, put_blocks=10, update_blocks=0, reveal_blocks=0)
    peers = args.store / "peers.json"

    miner = run_miner_window(
        store=store,
        lane=lane,
        hotkey="e2e-miner",
        uid=2,
        block=0,
        window_cfg=cfg,
        steps=args.steps,
        device="cpu",
        lr=1e-3,
        batches=train_batches,
    )
    if miner.get("status") != "ok":
        print("MINER_FAIL", json.dumps(miner, default=str))
        return 4

    validator = run_validator_window(
        store=store,
        lane=lane,
        block=10,
        window_cfg=cfg,
        peers_path=peers,
        holdout_batches=holdout,
        device="cpu",
        regression_eps=0.25,
    )
    if validator.get("status") != "ok":
        print("VALIDATOR_FAIL", json.dumps(validator, default=str))
        return 5

    final = load_global(store.get_global(lane.value))
    with tempfile.TemporaryDirectory(prefix="honmono-serve-") as tmp:
        pkg = materialize_serving_package(store.get_global(lane.value), tmp, lane=lane)
        lane_dir = Path(pkg) / lane.value
        assert (lane_dir / "model.py").is_file()
        assert (lane_dir / "model.safetensors").is_file()

    out = {
        "ok": True,
        "backbone": args.backbone,
        "architecture": final.meta.get("architecture"),
        "available_corpora": report["available"],
        "miner": {
            "status": miner["status"],
            "round": miner.get("round"),
            "digest": (miner.get("digest") or "")[:16],
            "commitment": miner.get("commitment"),
            "global_digest": (miner.get("global_digest") or "")[:16],
        },
        "validator": {
            "status": validator["status"],
            "published": validator.get("published"),
            "paid_top": validator.get("paid_top"),
            "used": validator.get("used"),
            "shares": validator.get("shares"),
            "commitment": validator.get("commitment"),
            "parent_mcc": validator.get("parent_mcc"),
            "next_mcc": validator.get("next_mcc"),
        },
        "final_round": final.round_index,
        "final_digest": final.digest[:16],
        "serving_materialized": True,
        "theta0": g0.digest[:16],
    }
    print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
