"""``honmono validator …`` — run and manage the compiled validator Docker image."""

from __future__ import annotations

import argparse
from pathlib import Path

from honmono.validator.docker_runner import (
    DEFAULT_CONTAINER_NAME,
    ValidatorImageConfig,
    logs_validator_container,
    pull_validator_image,
    run_doctor_container,
    run_validator_container,
    stop_validator_container,
)


def _add_common_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--image", default="", help="override Docker image (default bateesa/validatot)")
    p.add_argument("--gpu", action="store_true", help="enable NVIDIA GPU (--gpus all + :gpu image)")
    p.add_argument("--name", default=DEFAULT_CONTAINER_NAME, help="Docker container name")
    p.add_argument("--env-file", default="/opt/honmono-validator/.env", help="path to validator .env file")
    p.add_argument("--data-dir", default="/var/lib/honmono", help="host data dir (state + holdout)")
    p.add_argument(
        "--wallet-dir",
        default="/opt/honmono-validator/wallets",
        help="host wallets dir (ro; must be outside --data-dir)",
    )
    p.add_argument("--wallet.name", dest="wallet_name", default="", help="override HONMONO_WALLET_NAME")
    p.add_argument("--wallet.hotkey", dest="wallet_hotkey", default="", help="override HONMONO_WALLET_HOTKEY")
    p.add_argument("--netuid", type=int, default=None, help="override HONMONO_NETUID (default baked 140)")
    p.add_argument("--network", default="", help="override HONMONO_NETWORK (default baked finney)")
    p.add_argument("--print-cmd", action="store_true", help="print the docker command without running it")


def _cfg_from_args(args: argparse.Namespace, *, detach: bool = True) -> ValidatorImageConfig:
    return ValidatorImageConfig(
        image=str(getattr(args, "image", "") or ""),
        gpu=bool(getattr(args, "gpu", False)),
        container_name=str(getattr(args, "name", DEFAULT_CONTAINER_NAME)),
        env_file=Path(str(getattr(args, "env_file", "/opt/honmono-validator/.env"))),
        data_dir=Path(str(getattr(args, "data_dir", "/var/lib/honmono"))),
        wallet_dir=Path(str(getattr(args, "wallet_dir", "/opt/honmono-validator/wallets"))),
        memory=str(getattr(args, "memory", "") or ""),
        cpus=str(getattr(args, "cpus", "") or ""),
        eval_threads=getattr(args, "eval_threads", None),
        wallet_name=str(getattr(args, "wallet_name", "") or ""),
        wallet_hotkey=str(getattr(args, "wallet_hotkey", "") or ""),
        netuid=getattr(args, "netuid", None),
        network=str(getattr(args, "network", "") or ""),
        detach=detach,
    )


def register(sub: argparse._SubParsersAction) -> None:
    validator = sub.add_parser(
        "validator",
        help="run and manage the compiled Honmono validator Docker image",
    )
    cmds = validator.add_subparsers(dest="validator_cmd", required=True)

    p = cmds.add_parser("run", help="start the compiled validator container (bateesa/validatot)")
    _add_common_flags(p)
    p.add_argument("--foreground", action="store_true", help="run in foreground instead of detached")
    p.add_argument("--memory", default="", help="Docker memory cap (e.g. 4g)")
    p.add_argument("--cpus", default="", help="Docker CPU cap (e.g. 3)")
    p.add_argument("--eval-threads", type=int, default=None, help="HONMONO_DT_EVAL_THREADS override")
    p.set_defaults(func=_run)

    p = cmds.add_parser("doctor", help="run dt doctor --live inside the validator image")
    _add_common_flags(p)
    p.add_argument("--offline", action="store_true", help="skip --live checks")
    p.set_defaults(func=_doctor)

    p = cmds.add_parser("pull", help="pull the latest validator Docker image")
    p.add_argument("--image", default="")
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--print-cmd", action="store_true")
    p.set_defaults(func=_pull)

    p = cmds.add_parser("logs", help="follow validator container logs")
    p.add_argument("--name", default=DEFAULT_CONTAINER_NAME)
    p.add_argument("--tail", type=int, default=100)
    p.add_argument("--no-follow", action="store_true")
    p.set_defaults(func=_logs)

    p = cmds.add_parser("stop", help="stop and remove the validator container")
    p.add_argument("--name", default=DEFAULT_CONTAINER_NAME)
    p.set_defaults(func=_stop)


def _run(args: argparse.Namespace) -> int:
    cfg = _cfg_from_args(args, detach=not bool(args.foreground))
    return run_validator_container(cfg, print_only=bool(args.print_cmd))


def _doctor(args: argparse.Namespace) -> int:
    cfg = _cfg_from_args(args, detach=False)
    return run_doctor_container(cfg, live=not bool(args.offline), print_only=bool(args.print_cmd))


def _pull(args: argparse.Namespace) -> int:
    cfg = ValidatorImageConfig(image=str(args.image or ""), gpu=bool(args.gpu))
    return pull_validator_image(cfg, print_only=bool(args.print_cmd))


def _logs(args: argparse.Namespace) -> int:
    return logs_validator_container(
        container_name=str(args.name),
        follow=not bool(args.no_follow),
        tail=int(args.tail),
    )


def _stop(args: argparse.Namespace) -> int:
    return stop_validator_container(container_name=str(args.name))
