"""Launch and manage the compiled Honmono validator Docker container."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CPU_IMAGE = "bateesa/validatot:latest"
DEFAULT_GPU_IMAGE = "bateesa/validatot:gpu"
DEFAULT_CONTAINER_NAME = "honmono-validator"


@dataclass(frozen=True, slots=True)
class ValidatorImageConfig:
    image: str = ""
    gpu: bool = False
    container_name: str = DEFAULT_CONTAINER_NAME
    env_file: Path = Path("/opt/honmono-validator/.env")
    data_dir: Path = Path("/var/lib/honmono")
    wallet_dir: Path = Path("/opt/honmono-validator/wallets")
    metrics_bind: str = "127.0.0.1:9108:9108"
    memory: str = ""
    cpus: str = ""
    shm_size: str = "2g"
    tmpfs_size: str = "2g"
    eval_threads: int | None = None
    wallet_name: str = ""
    wallet_hotkey: str = ""
    netuid: int | None = None
    network: str = ""
    detach: bool = True

    @property
    def resolved_image(self) -> str:
        if self.image.strip():
            return self.image.strip()
        env_img = os.environ.get("HONMONO_VALIDATOR_IMAGE", "").strip()
        if env_img:
            return env_img
        return DEFAULT_GPU_IMAGE if self.gpu else DEFAULT_CPU_IMAGE


def _validate_wallet_isolation(cfg: ValidatorImageConfig) -> None:
    """Refuse mounting wallet_dir inside read-write data_dir (F4)."""
    data_resolved = Path(cfg.data_dir).expanduser().resolve()
    wallet_resolved = Path(cfg.wallet_dir).expanduser().resolve()
    if wallet_resolved == data_resolved or data_resolved in wallet_resolved.parents:
        raise ValueError(
            f"wallet_dir ({wallet_resolved}) must be outside read-write data_dir "
            f"({data_resolved}) so /wallets:ro stays genuinely read-only (F4)"
        )


def _common_docker_flags(cfg: ValidatorImageConfig) -> list[str]:
    _validate_wallet_isolation(cfg)
    cmd: list[str] = [
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges:true",
        f"--shm-size={cfg.shm_size}",
        "--tmpfs",
        f"/tmp:rw,noexec,nosuid,size={cfg.tmpfs_size}",
    ]
    if cfg.gpu:
        cmd.extend(["--gpus", "all", "-e", "HONMONO_DT_DEVICE=cuda"])
    if cfg.memory:
        cmd.extend(["--memory", cfg.memory])
    if cfg.cpus:
        cmd.extend(["--cpus", cfg.cpus])
    if cfg.env_file and str(cfg.env_file).strip():
        cmd.extend(["--env-file", str(cfg.env_file)])
    if cfg.eval_threads is not None:
        cmd.extend(["-e", f"HONMONO_DT_EVAL_THREADS={int(cfg.eval_threads)}"])
    if cfg.wallet_name:
        cmd.extend(["-e", f"HONMONO_WALLET_NAME={cfg.wallet_name}"])
    if cfg.wallet_hotkey:
        cmd.extend(["-e", f"HONMONO_WALLET_HOTKEY={cfg.wallet_hotkey}"])
    if cfg.netuid is not None:
        cmd.extend(["-e", f"HONMONO_NETUID={int(cfg.netuid)}"])
    if cfg.network:
        cmd.extend(["-e", f"HONMONO_NETWORK={cfg.network}"])
    cmd.extend([
        "-v",
        f"{cfg.data_dir}:/var/lib/honmono",
        "-v",
        f"{cfg.wallet_dir}:/wallets:ro",
    ])
    return cmd


def build_run_command(
    cfg: ValidatorImageConfig,
    *,
    extra_args: list[str] | None = None,
) -> list[str]:
    cmd: list[str] = ["docker", "run"]
    if cfg.detach:
        cmd.extend(["-d", "--restart", "unless-stopped"])
    else:
        cmd.append("--rm")
    cmd.extend(["--name", cfg.container_name])
    cmd.extend([
        "--log-driver",
        "json-file",
        "--log-opt",
        "max-size=50m",
        "--log-opt",
        "max-file=5",
    ])
    if cfg.metrics_bind:
        cmd.extend(["-p", cfg.metrics_bind])
    cmd.extend(_common_docker_flags(cfg))
    cmd.append(cfg.resolved_image)
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def build_doctor_command(cfg: ValidatorImageConfig, *, live: bool = True) -> list[str]:
    cmd: list[str] = ["docker", "run", "--rm"]
    cmd.extend(_common_docker_flags(cfg))
    cmd.append(cfg.resolved_image)
    cmd.extend(["dt", "doctor"])
    if live:
        cmd.append("--live")
    return cmd


def format_command(cmd: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in cmd)


def _require_docker() -> str:
    docker = shutil.which("docker")
    if not docker:
        raise SystemExit("docker is not installed or not on PATH; install Docker to run the validator image.")
    return docker


def run_validator_container(
    cfg: ValidatorImageConfig,
    *,
    extra_args: list[str] | None = None,
    print_only: bool = False,
) -> int:
    cmd = build_run_command(cfg, extra_args=extra_args)
    if print_only:
        print(format_command(cmd))
        return 0
    _require_docker()
    if cfg.detach:
        subprocess.run(
            ["docker", "rm", "-f", cfg.container_name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    return int(subprocess.run(cmd, check=False).returncode)


def run_doctor_container(
    cfg: ValidatorImageConfig,
    *,
    live: bool = True,
    print_only: bool = False,
) -> int:
    cmd = build_doctor_command(cfg, live=live)
    if print_only:
        print(format_command(cmd))
        return 0
    _require_docker()
    return int(subprocess.run(cmd, check=False).returncode)


def pull_validator_image(cfg: ValidatorImageConfig, *, print_only: bool = False) -> int:
    cmd = ["docker", "pull", cfg.resolved_image]
    if print_only:
        print(format_command(cmd))
        return 0
    _require_docker()
    return int(subprocess.run(cmd, check=False).returncode)


def logs_validator_container(
    container_name: str = DEFAULT_CONTAINER_NAME,
    *,
    follow: bool = True,
    tail: int = 100,
) -> int:
    _require_docker()
    cmd = ["docker", "logs", "--tail", str(max(1, int(tail)))]
    if follow:
        cmd.append("-f")
    cmd.append(container_name)
    return int(subprocess.run(cmd, check=False).returncode)


def stop_validator_container(container_name: str = DEFAULT_CONTAINER_NAME) -> int:
    _require_docker()
    return int(subprocess.run(["docker", "rm", "-f", container_name], check=False).returncode)
