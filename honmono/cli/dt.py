"""honmono dt … — offline distributed training (mechanism 1.5.0-dt)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from honmono.cli.common import emit
from honmono.core.lanes import Lane
from honmono.dt.aggregate import aggregate_updates
from honmono.dt.constants import DT_MINER_STEPS, MECHANISM_DT, TRAINING_MODE
from honmono.dt.round import run_round
from honmono.dt.score import score_update
from honmono.dt.state import init_global, load_global
from honmono.dt.train_local import resolve_device, synthetic_batches, train_local
from honmono.dt.update import load_update


def register(sub: argparse._SubParsersAction) -> None:
    dt = sub.add_parser(
        "dt",
        help=f"distributed training of the shared detector ({MECHANISM_DT}); CPU-first",
    )
    cmds = dt.add_subparsers(dest="dt_cmd", required=True)

    p = cmds.add_parser("init-global", help="create θ_0 from the canonical starter")
    p.add_argument("--lane", required=True, choices=[lane.value for lane in Lane])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_init_global)

    p = cmds.add_parser("train-local", help="train from global on CPU/CUDA; write a delta update")
    p.add_argument("--lane", required=True, choices=[lane.value for lane in Lane])
    p.add_argument("--global", dest="global_dir", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--hotkey", default="local-miner")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default=None, help="cpu or cuda (default HONMONO_DT_DEVICE)")
    p.add_argument("--synthetic", action="store_true", help="use learnable synthetic task pages")
    p.add_argument("--sources", action="append", default=[], help="factory sources root (repeatable)")
    p.add_argument("--testset", action="append", default=[], help="released competition folder (repeatable)")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--size", type=int, default=64)
    p.set_defaults(func=_train_local)

    p = cmds.add_parser("score", help="score update folders on a synthetic or provided holdout")
    p.add_argument("--global", dest="global_dir", required=True, type=Path)
    p.add_argument("--updates", required=True, type=Path, help="directory of update folders")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", default=None)
    p.set_defaults(func=_score)

    p = cmds.add_parser("aggregate", help="merge positive scored deltas into θ_{t+1}")
    p.add_argument("--global", dest="global_dir", required=True, type=Path)
    p.add_argument("--updates", required=True, type=Path)
    p.add_argument("--scores", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.set_defaults(func=_aggregate)

    p = cmds.add_parser("round", help="one offline round: train → score → aggregate")
    p.add_argument("--lane", required=True, choices=[lane.value for lane in Lane])
    p.add_argument("--global", dest="global_dir", required=True, type=Path)
    p.add_argument("--miners", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--steps", type=int, default=15)
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_round)

    p = cmds.add_parser("simulate", help="offline multi-window FileStore miner+validator sim")
    p.add_argument("--lane", required=True, choices=[lane.value for lane in Lane])
    p.add_argument("--root", required=True, type=Path, help="FileStore root")
    p.add_argument("--windows", type=int, default=3)
    p.add_argument("--miners", type=int, default=2)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_simulate)

    p = cmds.add_parser("miner-window", help="run one miner put window against a FileStore")
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--lane", required=True, choices=[lane.value for lane in Lane])
    p.add_argument("--hotkey", required=True)
    p.add_argument("--uid", type=int, required=True)
    p.add_argument("--block", type=int, required=True)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--device", default=None)
    p.set_defaults(func=_miner_window)

    p = cmds.add_parser("validator-window", help="run one validator sync window against a FileStore")
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--lane", required=True, choices=[lane.value for lane in Lane])
    p.add_argument("--block", type=int, required=True)
    p.add_argument("--peers", required=True, type=Path)
    p.add_argument("--device", default=None)
    p.set_defaults(func=_validator_window)

    p = cmds.add_parser("publish-global", help="emit dg1-style announce for latest FileStore global")
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--lane", required=True, choices=[lane.value for lane in Lane])
    p.set_defaults(func=_publish_global)

    p = cmds.add_parser("serve-global", help="write a distributed serving manifest for a global dir")
    p.add_argument("--global", dest="global_dir", required=True, type=Path)
    p.add_argument("--lane", required=True, choices=[lane.value for lane in Lane])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--score", type=float, default=1.0)
    p.add_argument("--materialize", type=Path, help="write Engine-ready package tree here")
    p.add_argument("--hf-repo", default="", help="override HONMONO_DT_HF_REPO in package_ref")
    p.add_argument("--smoke", action="store_true", default=True, help="smoke-test materialized package")
    p.add_argument("--no-smoke", action="store_true", help="skip serving smoke")
    p.set_defaults(func=_serve_global)

    p = cmds.add_parser("hf-push-global", help="upload a FileStore / local global checkpoint to HF")
    p.add_argument("--root", type=Path, help="FileStore root (mutually preferred with --global)")
    p.add_argument("--global", dest="global_dir", type=Path, help="explicit global checkpoint dir")
    p.add_argument("--lane", required=True, choices=[lane.value for lane in Lane])
    p.add_argument("--round", type=int, default=None)
    p.add_argument("--repo", default="", help="HF repo (default HONMONO_DT_HF_REPO)")
    p.set_defaults(func=_hf_push_global)

    p = cmds.add_parser("hf-pull-global", help="download latest (or --round) global from HF into FileStore")
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--lane", required=True, choices=[lane.value for lane in Lane])
    p.add_argument("--round", type=int, default=None)
    p.add_argument("--repo", default="")
    p.set_defaults(func=_hf_pull_global)

    p = cmds.add_parser("hf-pull-updates", help="download miner updates for a round from HF")
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--lane", required=True, choices=[lane.value for lane in Lane])
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--repo", default="")
    p.set_defaults(func=_hf_pull_updates)

    p = cmds.add_parser("miner-live", help="continuous miner put-windows from chain block height")
    from honmono.cli.common import add_chain_args
    add_chain_args(p)
    p.add_argument("--root", required=True, type=Path, help="FileStore root")
    p.add_argument("--lane", required=True, choices=[lane.value for lane in Lane] + ["all"])
    p.add_argument(
        "--uid",
        type=int,
        default=None,
        help="override metagraph UID (default: resolve from wallet hotkey)",
    )
    p.add_argument("--steps", type=int, default=DT_MINER_STEPS)
    p.add_argument("--device", default=None)
    p.add_argument("--poll", type=int, default=15)
    p.add_argument("--once", action="store_true")
    p.add_argument("--no-chain-write", action="store_true")
    p.set_defaults(func=_miner_live)

    p = cmds.add_parser("validator-live", help="continuous validator sync-windows from chain")
    add_chain_args(p)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--lane", required=True, choices=[lane.value for lane in Lane] + ["all"])
    p.add_argument("--peers", required=True, type=Path)
    p.add_argument("--state-dir", type=Path, default=Path("dt-validator-state"))
    p.add_argument("--device", default=None)
    p.add_argument("--poll", type=int, default=15)
    p.add_argument("--once", action="store_true")
    p.add_argument("--no-chain-write", action="store_true")
    p.set_defaults(func=_validator_live)

    p = cmds.add_parser(
        "hf-bootstrap",
        help="create HONMONO_DT_HF_REPO (if needed) and push local θ_0 for a lane",
    )
    p.add_argument("--root", required=True, type=Path, help="FileStore with local global")
    p.add_argument("--lane", required=True, choices=[lane.value for lane in Lane])
    p.add_argument("--round", type=int, default=0)
    p.add_argument("--repo", default="", help="override HONMONO_DT_HF_REPO")
    p.add_argument("--private", action="store_true")
    p.set_defaults(func=_hf_bootstrap)

    p = cmds.add_parser("status", help="show TRAINING_MODE and mechanism tag")
    p.set_defaults(func=_status)

    p = cmds.add_parser(
        "doctor",
        help="check HF, holdout, windows, allowlist, quorum, netuid, backbone readiness",
    )
    p.add_argument("--live", action="store_true", help="also ping chain block height")
    p.add_argument("--miner", action="store_true", help="hard-require miner update repo")
    p.set_defaults(func=_doctor)

    p = cmds.add_parser("datasets", help="show mounted real forgery corpora status")
    p.add_argument("--lane", default="", choices=["", *[lane.value for lane in Lane]])
    p.add_argument("--split", default="train", choices=["train", "val", "test", "holdout"])
    p.set_defaults(func=_datasets)

    p = cmds.add_parser(
        "datasets-pull",
        help="download forgery corpora from Hugging Face into HONMONO_DATA_ROOT",
    )
    p.add_argument(
        "--names",
        nargs="*",
        default=None,
        help="HF catalog keys (use --allow-noncommercial for research/testnet packs)",
    )
    p.add_argument("--root", type=Path, default=None, help="override HONMONO_DATA_ROOT")
    p.add_argument("--force", action="store_true")
    p.add_argument("--include-large", action="store_true", help="also pull RealText-V2")
    p.add_argument(
        "--smoke",
        action="store_true",
        help="smaller HF slices when available (AIForge TestingSet; RealText-V2 part000 and part002)",
    )
    p.add_argument(
        "--allow-noncommercial",
        action="store_true",
        help="explicitly permit CC BY-NC / NC-SA packs (testnet/research only; D13)",
    )
    p.set_defaults(func=_datasets_pull)


def _init_global(args: argparse.Namespace) -> int:
    state = init_global(Lane.parse(args.lane), args.out, seed=args.seed)
    emit({"lane": state.lane.value, "round": state.round_index, "digest": state.digest, "out": str(args.out)})
    return 0


def _train_local(args: argparse.Namespace) -> int:
    from honmono.dt.data import batches_from_items, synthetic_task_batches
    from honmono.starter.common import gather

    global_state = load_global(args.global_dir)
    device = resolve_device(args.device)
    source = "synthetic"
    if args.sources or args.testset:
        items = gather(global_state.lane, list(args.sources), list(args.testset))
        batches = batches_from_items(
            items, batch_size=int(args.batch_size), size=int(args.size), seed=1,
        )
        if not batches:
            raise SystemExit("no loadable training batches from --sources/--testset")
        source = "pages"
    else:
        batches = synthetic_task_batches(
            global_state.lane, n=4, batch=int(args.batch_size), size=int(args.size),
            seed=1, signal_strength=0.9,
        )
        if args.synthetic:
            source = "synthetic_task"
    update = train_local(
        global_state, batches, out=args.out, hotkey=args.hotkey,
        steps=args.steps, lr=args.lr, device=device,
    )
    emit({"hotkey": update.manifest.hotkey, "kind": update.manifest.kind,
          "global_digest": update.manifest.global_digest, "device": device,
          "source": source, "batches": len(batches), "out": str(args.out)})
    return 0


def _score(args: argparse.Namespace) -> int:
    global_state = load_global(args.global_dir)
    device = resolve_device(args.device)
    holdout = synthetic_batches(global_state.lane, n=3, batch=2, size=64, seed=99)
    rows = []
    for path in sorted(p for p in args.updates.iterdir() if p.is_dir()):
        update_dir = path / "update" if (path / "update").is_dir() else path
        if not (update_dir / "model.safetensors").is_file():
            continue
        update = load_update(update_dir)
        scored = score_update(global_state, update, holdout, device=device)
        rows.append({
            "hotkey": scored.hotkey, "score": scored.score,
            "loss_before": scored.loss_before, "loss_after": scored.loss_after,
            "path": str(update_dir),
        })
    args.out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    emit({"wrote": str(args.out), "n": len(rows)})
    return 0


def _aggregate(args: argparse.Namespace) -> int:
    from honmono.dt.score import ContributionScore

    global_state = load_global(args.global_dir)
    scores_raw = json.loads(args.scores.read_text(encoding="utf-8"))
    scores = [
        ContributionScore(r["hotkey"], float(r["score"]), float(r["loss_before"]), float(r["loss_after"]))
        for r in scores_raw
    ]
    updates = []
    for path in sorted(p for p in args.updates.iterdir() if p.is_dir()):
        update_dir = path / "update" if (path / "update").is_dir() else path
        if (update_dir / "model.safetensors").is_file():
            updates.append(load_update(update_dir))
    result = aggregate_updates(global_state, updates, scores, out=args.out)
    emit({
        "next_digest": result.next_global.digest,
        "used": result.used,
        "dropped": result.dropped,
        "shares": result.weights,
        "out": str(args.out),
    })
    return 0


def _round(args: argparse.Namespace) -> int:
    report = run_round(
        lane=Lane.parse(args.lane),
        global_dir=args.global_dir,
        miners_dir=args.miners,
        out=args.out,
        steps=args.steps,
        device=resolve_device(args.device),
        seed=args.seed,
    )
    emit({
        "lane": report.lane,
        "parent": report.parent_digest,
        "next": report.next_digest,
        "used": report.used,
        "dropped": report.dropped,
        "shares": report.payout_shares,
    })
    return 0


def _doctor(args: argparse.Namespace) -> int:
    from honmono.dt.doctor import run_dt_doctor

    report = run_dt_doctor(live=bool(args.live), miner=bool(getattr(args, "miner", False)))
    emit(report)
    return 0 if report.get("ok") else 1


def _status(args: argparse.Namespace) -> int:
    del args
    emit({
        "training_mode": TRAINING_MODE,
        "mechanism_dt": MECHANISM_DT,
        "device_default": resolve_device(None),
        "cuda_available": __import__("torch").cuda.is_available(),
    })
    return 0


def _datasets(args: argparse.Namespace) -> int:
    from honmono.dt.datasets import Split, dataset_size_report, load_mixed, status_report

    report = status_report()
    if args.lane:
        lane_obj = Lane.parse(args.lane)
        split_obj = Split(args.split)
        samples = load_mixed(lane=lane_obj, split=split_obj)
        report["lane"] = args.lane
        report["split"] = args.split
        report["sample_count"] = len(samples)
        report["by_dataset"] = {}
        for sample in samples:
            report["by_dataset"][sample.dataset] = int(
                report["by_dataset"].get(sample.dataset, 0)
            ) + 1
        report["dataset_sizes"] = dataset_size_report(lane_obj, split=split_obj)
    emit(report)
    return 0


def _datasets_pull(args: argparse.Namespace) -> int:
    from honmono.dt.datasets import pull_all

    reports = pull_all(
        names=list(args.names) if args.names else None,
        dest_root=args.root,
        force=bool(args.force),
        skip_large=not bool(args.include_large),
        smoke=bool(args.smoke),
        allow_noncommercial=bool(getattr(args, "allow_noncommercial", False)),
    )
    emit({"pulled": reports})
    return 0 if all(r.get("status") != "error" for r in reports) else 1


def _simulate(args: argparse.Namespace) -> int:
    import os

    from honmono.dt.data import synthetic_task_batches
    from honmono.dt.miner_loop import run_miner_window
    from honmono.dt.store import FileStore
    from honmono.dt.validator_loop import run_validator_window
    from honmono.dt.windows import WindowConfig

    # Offline simulation must NEVER report to a live API server or require multi-validator quorum.
    saved_env = {
        k: os.environ.pop(k, None)
        for k in ("HONMONO_API_URL", "HONMONO_REPORT_URL", "HONMONO_DT_HF_REPO", "HONMONO_DT_HF_TOKEN")
    }
    try:
        lane = Lane.parse(args.lane)
        device = resolve_device(args.device)
        store = FileStore(args.root)
        try:
            store.get_global(lane.value)
        except FileNotFoundError:
            seed_dir = args.root / "_seed_global"
            init_global(lane, seed_dir, seed=args.seed)
            store.put_global(lane.value, 0, seed_dir)

        cfg = WindowConfig(window_blocks=20, put_blocks=10, update_blocks=0, reveal_blocks=0)
        holdout_seed = args.seed + 99
        holdout = synthetic_task_batches(
            lane, seed=holdout_seed, n=4, batch=4, size=64, signal_strength=0.9,
        )
        from honmono.dt.train_local import synthetic_batches as noise_batches_fn

        peers_path = args.root / "peers.json"
        n_miners = max(1, int(args.miners))
        reports = []
        for w in range(int(args.windows)):
            put_block = w * cfg.window_blocks
            for i in range(n_miners):
                if i == 0:
                    batches = synthetic_task_batches(
                        lane, seed=holdout_seed, n=4, batch=4, size=64, signal_strength=0.9,
                    )
                    steps, lr = int(args.steps), 1e-2
                else:
                    batches = noise_batches_fn(lane, n=4, batch=4, size=64, seed=7 + i)
                    steps, lr = max(1, int(args.steps) // 10), 1e-5
                reports.append(
                    run_miner_window(
                        store=store,
                        lane=lane,
                        hotkey=f"miner-{i}",
                        uid=i,
                        block=put_block,
                        window_cfg=cfg,
                        steps=steps,
                        device=device,
                        lr=lr,
                        batches=batches,
                    )
                )
            sync_block = w * cfg.window_blocks + cfg.put_blocks
            reports.append(
                run_validator_window(
                    store=store,
                    lane=lane,
                    block=sync_block,
                    window_cfg=cfg,
                    peers_path=peers_path,
                    holdout_batches=holdout,
                    device=device,
                    merge_quorum=1,
                )
            )

        latest = load_global(store.get_global(lane.value))
        emit({
            "lane": lane.value,
            "windows": int(args.windows),
            "miners": n_miners,
            "latest_round": latest.round_index,
            "latest_digest": latest.digest,
            "reports": reports,
        })
        return 0
    finally:
        for k, v in saved_env.items():
            if v is not None:
                os.environ[k] = v


def _miner_window(args: argparse.Namespace) -> int:
    from honmono.dt.miner_loop import run_miner_window
    from honmono.dt.store import FileStore
    from honmono.dt.windows import WindowConfig

    report = run_miner_window(
        store=FileStore(args.root),
        lane=Lane.parse(args.lane),
        hotkey=args.hotkey,
        uid=int(args.uid),
        block=int(args.block),
        window_cfg=WindowConfig(),
        steps=int(args.steps),
        device=resolve_device(args.device),
    )
    emit(report)
    return 0 if report.get("status") in {"ok", "wait"} else 1


def _validator_window(args: argparse.Namespace) -> int:
    from honmono.dt.data import synthetic_task_batches
    from honmono.dt.store import FileStore
    from honmono.dt.validator_loop import run_validator_window
    from honmono.dt.windows import WindowConfig

    lane = Lane.parse(args.lane)
    holdout = synthetic_task_batches(lane, seed=99, n=4, batch=4, size=64)
    report = run_validator_window(
        store=FileStore(args.root),
        lane=lane,
        block=int(args.block),
        window_cfg=WindowConfig(),
        peers_path=args.peers,
        holdout_batches=holdout,
        device=resolve_device(args.device),
    )
    emit(report)
    return 0 if report.get("status") in {"ok", "wait"} else 1


def _publish_global(args: argparse.Namespace) -> int:
    from honmono.chain.commitments import DtGlobalCommitment
    from honmono.dt.store import FileStore

    lane = Lane.parse(args.lane)
    store = FileStore(args.root)
    try:
        path = store.get_global(lane.value)
    except FileNotFoundError:
        emit({"error": "missing_global"})
        return 1
    state = load_global(path)
    dg1 = DtGlobalCommitment.for_global(lane.value, state.round_index, state.digest).encode()
    emit({
        "lane": lane.value,
        "round": state.round_index,
        "digest": state.digest,
        "commitment": dg1,
        "path": str(path),
    })
    return 0


def _serve_global(args: argparse.Namespace) -> int:
    from honmono.dt.serving_bridge import write_global_serving

    state = load_global(args.global_dir)
    lane = Lane.parse(args.lane)
    if state.lane != lane:
        emit({"error": "lane_mismatch", "global_lane": state.lane.value, "requested": lane.value})
        return 1
    do_smoke = bool(args.smoke) and not bool(args.no_smoke)
    manifest = write_global_serving(
        args.out,
        lane,
        args.global_dir,
        round_index=state.round_index,
        digest=state.digest,
        score=float(args.score),
        hf_repo=(args.hf_repo or None),
        materialize_to=args.materialize,
        smoke=do_smoke and args.materialize is not None,
    )
    entry = manifest["serving"]["lanes"][0]
    emit({
        "out": str(args.out),
        "mode": "distributed",
        "digest": state.digest,
        "package_ref": entry.get("package_ref"),
        "package_root": entry.get("package_root"),
        "lanes": 1,
    })
    return 0


def _hf_push_global(args: argparse.Namespace) -> int:
    from honmono.dt.hf_store import HfDtStore, HfStoreError
    from honmono.dt.store import FileStore

    lane = Lane.parse(args.lane)
    try:
        if args.global_dir is not None:
            cache = FileStore(args.root) if args.root else FileStore(args.global_dir.parent)
            if args.round is not None:
                round_index = int(args.round)
            else:
                round_index = load_global(args.global_dir).round_index
            hf = HfDtStore(cache, repo=args.repo or None)
            ref = hf.push_global(lane.value, round_index, args.global_dir)
        else:
            if args.root is None:
                raise SystemExit("pass --root or --global")
            store = FileStore(args.root)
            path = store.get_global(lane.value, args.round)
            state = load_global(path)
            hf = HfDtStore(store, repo=args.repo or None)
            ref = hf.push_global(lane.value, state.round_index, path)
    except (HfStoreError, FileNotFoundError) as exc:
        emit({"error": str(exc)})
        return 1
    emit({"uri": ref.as_uri(), "repo": ref.repo, "revision": ref.revision, "path": ref.path_in_repo})
    return 0


def _hf_pull_global(args: argparse.Namespace) -> int:
    from honmono.dt.hf_store import HfDtStore, HfStoreError
    from honmono.dt.store import FileStore

    try:
        hf = HfDtStore(FileStore(args.root), repo=args.repo or None)
        path = hf.pull_global(args.lane, args.round)
        state = load_global(path)
    except (HfStoreError, FileNotFoundError) as exc:
        emit({"error": str(exc)})
        return 1
    emit({"path": str(path), "round": state.round_index, "digest": state.digest})
    return 0


def _hf_pull_updates(args: argparse.Namespace) -> int:
    from honmono.dt.hf_store import HfDtStore, HfStoreError
    from honmono.dt.store import FileStore

    try:
        hf = HfDtStore(FileStore(args.root), repo=args.repo or None)
        paths = hf.pull_updates(args.lane, int(args.round))
    except HfStoreError as exc:
        emit({"error": str(exc)})
        return 1
    emit({"n": len(paths), "paths": [str(p) for p in paths]})
    return 0


def _miner_live(args: argparse.Namespace) -> int:
    import contextlib

    from honmono.cli.common import open_chain
    from honmono.dt.live import run_miner_live
    from honmono.dt.store import FileStore
    from honmono.dt.sync_global import resolve_miner_uid

    chain, wallet, _ = open_chain(args, sign=not args.no_chain_write)
    hotkey = getattr(args, "dev_hotkey", None) or "miner"
    if wallet is not None:
        with contextlib.suppress(Exception):
            hotkey = wallet.hotkey.ss58_address
    uid = args.uid
    if uid is None:
        try:
            uid = resolve_miner_uid(chain, str(hotkey))
        except LookupError as exc:
            emit({"error": str(exc), "hint": "register hotkey or pass --uid"})
            return 2
    emit({"hotkey": str(hotkey), "uid": int(uid)})
    lanes = list(Lane) if str(args.lane) == "all" else [Lane.parse(args.lane)]
    return run_miner_live(
        chain=chain,
        store=FileStore(args.root),
        lane=lanes if len(lanes) > 1 else lanes[0],
        hotkey=str(hotkey),
        uid=int(uid),
        poll_seconds=int(args.poll),
        once=bool(args.once),
        steps=int(args.steps),
        device=resolve_device(args.device),
        write_chain=not args.no_chain_write,
    )


def _validator_live(args: argparse.Namespace) -> int:
    del args
    emit({
        "error": "validator runs via the compiled Docker image (bateesa/validatot:latest)",
        "hint": "run `honmono validator run` or `./scripts/run_validator.sh` (see docs/README_VALIDATOR.md)",
    })
    return 2


def _hf_bootstrap(args: argparse.Namespace) -> int:
    from honmono.dt.hf_store import HfDtStore, HfStoreError
    from honmono.dt.store import FileStore

    store = FileStore(args.root)
    try:
        src = store.get_global(args.lane, int(args.round))
    except FileNotFoundError:
        emit({"error": f"no local global for {args.lane} r{args.round} — run init-global first"})
        return 2
    try:
        hf = HfDtStore(
            store,
            repo=args.repo or None,
            private=True if args.private else None,
        )
        hf.ensure_repo()
        ref = hf.push_global(args.lane, int(args.round), src)
    except HfStoreError as exc:
        emit({"error": str(exc)})
        return 1
    emit({"ok": True, "uri": ref.as_uri(), "repo": hf.repo, "lane": args.lane, "round": int(args.round)})
    return 0
