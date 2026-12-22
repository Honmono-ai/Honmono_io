"""The ``honmono`` command."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from honmono import __version__
from honmono.cli import dt, miner, validator
from honmono.cli.common import add_chain_args, emit, open_chain, setup_logging
from honmono.core.constants import MECHANISM_VERSION, NETUID
from honmono.core.lanes import Lane


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="honmono",
        description=f"Honmono document forgery detection subnet (netuid {NETUID}), "
                    f"release {__version__}, mechanism {MECHANISM_VERSION} (distributed training)",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    miner.register(sub)
    validator.register(sub)
    dt.register(sub)

    p = sub.add_parser(
        "api",
        help="local package probe API (dev). Customer traffic uses sibling honmono-api",
    )
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--package", default="", help="package root with scan/, photo/, digital/")
    p.set_defaults(func=_api)

    p = sub.add_parser("damage", help="apply the damage tool to one file")
    p.add_argument("--lane", required=True, choices=[lane.value for lane in Lane])
    p.add_argument("--in", dest="src", required=True)
    p.add_argument("--out", dest="dst", required=True)
    p.add_argument("--chain", help="e.g. 'jpeg:quality=40;resize:scale=0.5' (default: random)")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_damage)

    chain = sub.add_parser("chain", help="chain utilities")
    cmds = chain.add_subparsers(dest="chain_cmd", required=True)
    p = cmds.add_parser("doctor", help="check every chain read path against a live node")
    add_chain_args(p)
    p.set_defaults(func=_doctor)
    return parser


def _api(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError as exc:
        raise SystemExit("install the api extra: pip install -e '.[api]'") from exc
    from honmono.api.app import create_app

    root = Path(args.package) if args.package else None
    uvicorn.run(create_app(root), host=args.host, port=args.port)
    return 0


def _damage(args: argparse.Namespace) -> int:
    from honmono.media.damage import apply_to_file, parse_chain, sample_chain

    lane = Lane.parse(args.lane)
    chain = parse_chain(args.chain) if args.chain else sample_chain(lane, random.Random(args.seed))
    apply_to_file(lane, Path(args.src), Path(args.dst), chain)
    print("applied " + ";".join(op.tag() for op in chain))
    return 0


def _doctor(args: argparse.Namespace) -> int:
    chain, _, _ = open_chain(args, sign=False)
    found: dict[str, object] = {}
    checks = {
        "block": lambda: chain.block(),
        "timestamp": lambda: chain.timestamp(chain.block()),
        "metagraph_neurons": lambda: len(chain.snapshot(refresh=True)),
        "commitments": lambda: len(chain.commitments()),
        "owner_hotkey": lambda: chain.owner_hotkey(),
        "last_step_block": lambda: chain.last_step_block(),
    }
    for name, call in checks.items():
        try:
            found[name] = call()
        except Exception as exc:  # noqa: BLE001
            found[name] = f"FAILED: {exc}"
    found["paths"] = getattr(chain, "paths", {})
    emit(found)
    return 0 if not any(str(v).startswith("FAILED") for v in found.values()) else 1


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.verbose)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
