"""honmono miner … — starter package helpers for the shared DT detector."""

from __future__ import annotations

import argparse
from pathlib import Path

from honmono.cli.common import emit
from honmono.core.lanes import Lane
from honmono.core.package import PackageError, scan_submission


def register(sub: argparse._SubParsersAction) -> None:
    miner = sub.add_parser("miner", help="init/check starter packages (DT uses honmono dt …)")
    cmds = miner.add_subparsers(dest="miner_cmd", required=True)

    p = cmds.add_parser("init", help="copy a starter package for a lane (architecture reference)")
    p.add_argument("--lane", required=True, choices=[lane.value for lane in Lane])
    p.add_argument("--out", default="submission", help="folder")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=_init)

    p = cmds.add_parser("check", help="validate a package layout and smoke-run it")
    p.add_argument("path", nargs="?", default="submission")
    p.add_argument("--no-run", action="store_true", help="static checks only")
    p.set_defaults(func=_check)

    p = cmds.add_parser("hash", help="print a package tree digest")
    p.add_argument("path", nargs="?", default="submission")
    p.set_defaults(func=_hash)


def _init(args: argparse.Namespace) -> int:
    from honmono.miner.package import init

    target = init(args.lane, Path(args.out), force=args.force)
    print(f"starter {args.lane} package copied to {target}")
    print("product path: train deltas with `honmono dt train-local` / `honmono dt miner-live`")
    return 0


def _check(args: argparse.Namespace) -> int:
    from honmono.miner.package import check

    try:
        report = check(Path(args.path), smoke=not args.no_run)
    except PackageError as exc:
        print(f"refused: {exc}")
        return 1
    emit(report.to_dict())
    return 0 if report.ok else 1


def _hash(args: argparse.Namespace) -> int:
    submission = scan_submission(Path(args.path))
    print(submission.digest)
    for lane, package in submission.lanes.items():
        print(f"  {lane.value:<6} {package.digest}  {package.size:,} bytes")
    return 0
