"""Turn a DT global checkpoint into a lane package the API Engine can load."""

from __future__ import annotations

import shutil
from pathlib import Path

import yaml

from honmono.core.lanes import Lane
from honmono.core.package import CONFIG_FILE, WEIGHTS_FILE
from honmono.dt.constants import GLOBAL_WEIGHTS
from honmono.dt.state import load_global
from honmono.miner.package import STARTER_ROOT


def materialize_serving_package(
    global_dir: Path | str,
    dest: Path | str,
    *,
    lane: Lane | str | None = None,
) -> Path:
    """Write ``dest/{lane}/{model.py,model_config.yaml,model.safetensors}`` from θ.

    Returns ``dest`` (package root suitable for ``Engine(dest)`` / package_root).
    """
    src = Path(global_dir)
    state = load_global(src)
    lane_obj = Lane.parse(lane) if lane is not None else state.lane
    if lane_obj != state.lane:
        raise ValueError(f"lane mismatch: checkpoint={state.lane.value} requested={lane_obj.value}")

    root = Path(dest)
    lane_dir = root / lane_obj.value
    if lane_dir.exists():
        shutil.rmtree(lane_dir)
    lane_dir.mkdir(parents=True, exist_ok=True)

    arch = str((state.meta or {}).get("architecture") or "starter")
    if arch == "doc_forensic":
        pkg = Path(__file__).resolve().parents[1] / "backbone" / "package"
    else:
        pkg = STARTER_ROOT / lane_obj.value / "package"
    model_py = pkg / "model.py"
    cfg_src = pkg / CONFIG_FILE
    if not model_py.is_file():
        raise FileNotFoundError(f"package model.py missing at {model_py}")
    if not cfg_src.is_file():
        raise FileNotFoundError(f"package {CONFIG_FILE} missing at {cfg_src}")
    shutil.copy2(model_py, lane_dir / "model.py")

    weights_src = src / GLOBAL_WEIGHTS
    if not weights_src.is_file():
        raise FileNotFoundError(f"missing weights at {weights_src}")
    shutil.copy2(weights_src, lane_dir / WEIGHTS_FILE)

    raw = yaml.safe_load(cfg_src.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"invalid package config at {cfg_src}")
    raw = dict(raw)
    raw["version"] = f"dt-{state.round_index}"
    raw["name"] = str(raw.get("name") or f"honmono-global-{lane_obj.value}")[:64]
    raw["lane"] = lane_obj.value
    block_key = "doc_forensic" if arch == "doc_forensic" else "starter"
    block = dict(raw.get(block_key) or {})
    block["digest"] = state.digest
    block["round"] = state.round_index
    block["mode"] = "distributed"
    block["architecture"] = arch
    raw[block_key] = block
    (lane_dir / CONFIG_FILE).write_text(
        yaml.safe_dump(raw, sort_keys=False), encoding="utf-8",
    )
    return root


def smoke_serving_package(
    package_root: Path | str,
    *,
    items: int = 4,
) -> dict[str, object]:
    """Run package layout + predict smoke on a materialized serving tree.

    Raises ``RuntimeError`` if any lane smoke fails.
    """
    from honmono.miner.package import check

    root = Path(package_root)
    report = check(root, smoke=True, items=int(items))
    errors: list[str] = []
    for lane_check in report.lanes:
        lane_name = getattr(lane_check.lane, "value", lane_check.lane)
        errors.extend(f"{lane_name}: {err}" for err in (lane_check.errors or []))
    payload: dict[str, object] = {
        "ok": report.ok and not errors,
        "lanes": [getattr(c.lane, "value", c.lane) for c in report.lanes],
        "errors": errors,
    }
    if errors:
        raise RuntimeError("serving smoke failed: " + "; ".join(errors[:5]))
    return payload
