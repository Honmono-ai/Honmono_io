"""Tests for the Docker-based validator runner and CLI in Honmono_io."""

from __future__ import annotations

import subprocess
from pathlib import Path

from honmono.cli.main import build_parser
from honmono.validator.docker_runner import (
    DEFAULT_CPU_IMAGE,
    DEFAULT_GPU_IMAGE,
    ValidatorImageConfig,
    build_doctor_command,
    build_run_command,
)


def test_build_run_command_cpu_defaults() -> None:
    cfg = ValidatorImageConfig()
    cmd = build_run_command(cfg)
    assert cmd[:4] == ["docker", "run", "-d", "--restart"]
    assert "--read-only" in cmd
    assert "--cap-drop=ALL" in cmd
    assert "--security-opt=no-new-privileges:true" in cmd
    assert "--gpus" not in cmd
    assert DEFAULT_CPU_IMAGE in cmd
    assert "/var/lib/honmono:/var/lib/honmono" in cmd
    assert "/opt/honmono-validator/wallets:/wallets:ro" in cmd


def test_wallet_dir_inside_data_dir_is_refused() -> None:
    import pytest

    cfg = ValidatorImageConfig(
        data_dir=Path("/var/lib/honmono"),
        wallet_dir=Path("/var/lib/honmono/wallets"),
    )
    with pytest.raises(ValueError, match="outside read-write data_dir"):
        build_run_command(cfg)


def test_build_run_command_gpu_and_overrides() -> None:
    cfg = ValidatorImageConfig(
        gpu=True,
        memory="8g",
        cpus="4",
        eval_threads=2,
        wallet_name="myval",
        wallet_hotkey="hk1",
        netuid=737,
        network="test",
    )
    cmd = build_run_command(cfg)
    assert "--gpus" in cmd
    assert "HONMONO_DT_DEVICE=cuda" in cmd
    assert DEFAULT_GPU_IMAGE in cmd
    assert "HONMONO_WALLET_NAME=myval" in cmd
    assert "HONMONO_WALLET_HOTKEY=hk1" in cmd
    assert "HONMONO_NETUID=737" in cmd
    assert "HONMONO_NETWORK=test" in cmd
    assert "HONMONO_DT_EVAL_THREADS=2" in cmd


def test_build_doctor_command_includes_live() -> None:
    cmd = build_doctor_command(ValidatorImageConfig(), live=True)
    assert cmd[:3] == ["docker", "run", "--rm"]
    assert cmd[-3:] == ["dt", "doctor", "--live"]


def test_cli_validator_print_cmd(capsys) -> None:
    parser = build_parser()
    args = parser.parse_args(["validator", "run", "--gpu", "--print-cmd"])
    rc = args.func(args)
    assert rc == 0
    out = capsys.readouterr().out
    assert "docker run" in out
    assert DEFAULT_GPU_IMAGE in out
    assert "--gpus all" in out

    args2 = parser.parse_args(["validator", "doctor", "--print-cmd"])
    assert args2.func(args2) == 0
    out2 = capsys.readouterr().out
    assert "dt doctor --live" in out2


def test_run_validator_shell_script_syntax() -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_validator.sh"
    assert script.is_file()
    res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
