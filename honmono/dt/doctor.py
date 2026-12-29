"""DT readiness doctor — HF, holdout, windows, allowlist, quorum, netuid, backbone."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from honmono.core.constants import MAINNET_NETUID, NETUID, TESTNET_NETUID
from honmono.dt.canonical import backbone_name
from honmono.dt.constants import (
    DT_ALLOW_SYNTHETIC_HOLDOUT,
    DT_ALLOWLIST_FAIL_CLOSED,
    DT_BACKBONE,
    DT_HF_REPO,
    DT_HF_TOKEN,
    DT_HOLDOUT_N,
    DT_HOLDOUT_ROOT,
    DT_HOLDOUT_SECRET,
    DT_MERGE_QUORUM,
    DT_PAID_TOP,
    DT_PUT_BLOCKS,
    DT_REVEAL_BLOCKS,
    DT_UPDATE_BLOCKS,
    DT_WINDOW_BLOCKS,
    MECHANISM_DT,
    TRAINING_MODE,
)


def _flag(raw: str) -> bool:
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def run_dt_doctor(*, live: bool = False, miner: bool = False) -> dict[str, Any]:
    """Return a checklist report. ``ok`` is False if any hard check fails."""
    checks: list[dict[str, Any]] = []
    hard_fail = False

    def add(name: str, ok: bool, detail: str, *, hard: bool = False) -> None:
        nonlocal hard_fail
        checks.append({"name": name, "ok": bool(ok), "detail": detail, "hard": hard})
        if hard and not ok:
            hard_fail = True

    add("mechanism", True, f"{MECHANISM_DT} mode={TRAINING_MODE}")
    add(
        "backbone",
        True,
        f"effective={backbone_name()} env={DT_BACKBONE or '(unset)'}",
    )

    netuid = int(NETUID or 0)
    add(
        "netuid",
        netuid in {TESTNET_NETUID, MAINNET_NETUID},
        f"NETUID={netuid} (expect {TESTNET_NETUID} test / {MAINNET_NETUID} main)",
        hard=True,
    )

    hf_repo = (DT_HF_REPO or "").strip()
    add(
        "hf_repo",
        bool(hf_repo),
        hf_repo or "HONMONO_DT_HF_REPO unset — set for live multi-host θ",
        hard=True,
    )
    api_url = (os.environ.get("HONMONO_API_URL") or os.environ.get("HONMONO_REPORT_URL") or "").strip()
    has_api_relay = bool(api_url)
    has_hf_token = bool((DT_HF_TOKEN or "").strip())
    if miner:
        add(
            "hf_token",
            True,
            "read-only global HF mode (miners push only to HONMONO_DT_MINER_HF_REPO)",
            hard=False,
        )
    else:
        add(
            "hf_token",
            has_hf_token or has_api_relay,
            (
                "set (publisher write mode)"
                if has_hf_token
                else (
                    "read-only HF mode (signed receipts relayed via honmono-api; Issue 7)"
                    if has_api_relay
                    else (
                        "HONMONO_DT_HF_TOKEN / HF_TOKEN unset "
                        "(set token or configure HONMONO_API_URL)"
                    )
                )
            ),
            hard=bool(hf_repo) and not has_api_relay,
        )

    holdout_root = (DT_HOLDOUT_ROOT or "").strip()
    secret = (DT_HOLDOUT_SECRET or "").strip()
    synth = _flag(DT_ALLOW_SYNTHETIC_HOLDOUT)
    holdout_needed = (not miner) and (not synth)
    holdout_path = Path(holdout_root).expanduser() if holdout_root else None
    holdout_present = bool(holdout_path and holdout_path.is_dir())
    add(
        "holdout_root",
        holdout_present or synth or miner,
        (
            str(holdout_path)
            if holdout_present
            else (
                holdout_root + " missing on disk"
                if holdout_root
                else (
                    "miner hosts do not keep validator holdout"
                    if miner
                    else ("synthetic allowed (CI)" if synth else "HONMONO_DT_HOLDOUT_ROOT unset")
                )
            )
        ),
        hard=holdout_needed,
    )
    if holdout_needed:
        from honmono.dt.datasets.base import list_images

        n_holdout = 0
        if holdout_present and holdout_path is not None:
            n_holdout = len(list_images(holdout_path))
        add(
            "holdout_pages",
            n_holdout >= DT_HOLDOUT_N,
            f"{n_holdout} sealed pages under {holdout_path} (need ≥{DT_HOLDOUT_N})",
            hard=True,
        )
    add(
        "holdout_secret",
        bool(secret) or synth or miner,
        "set"
        if secret
        else (
            "miner hosts do not keep validator holdout"
            if miner
            else ("optional under synthetic" if synth else "HONMONO_DT_HOLDOUT_SECRET unset")
        ),
        hard=holdout_needed,
    )
    add(
        "holdout_n",
        DT_HOLDOUT_N >= 128 or synth or miner,
        (
            "skipped on miner hosts"
            if miner
            else f"HONMONO_DT_HOLDOUT_N={DT_HOLDOUT_N} (live recommend ≥256)"
        ),
        hard=holdout_needed,
    )

    add(
        "windows",
        DT_WINDOW_BLOCKS > 0
        and DT_UPDATE_BLOCKS >= 0
        and DT_PUT_BLOCKS > 0
        and DT_REVEAL_BLOCKS >= 0
        and (DT_UPDATE_BLOCKS + DT_PUT_BLOCKS + DT_REVEAL_BLOCKS) < DT_WINDOW_BLOCKS,
        (
            f"window={DT_WINDOW_BLOCKS} update={DT_UPDATE_BLOCKS} "
            f"put={DT_PUT_BLOCKS} reveal={DT_REVEAL_BLOCKS}"
        ),
        hard=True,
    )
    add(
        "merge_quorum",
        DT_MERGE_QUORUM >= 1,
        f"HONMONO_DT_MERGE_QUORUM={DT_MERGE_QUORUM} (mainnet recommend ≥2)",
        hard=True,
    )
    if DT_MERGE_QUORUM < 2 and netuid == MAINNET_NETUID:
        add("merge_quorum_mainnet", False, "mainnet quorum < 2 — solo publish risk", hard=True)

    add("paid_top", DT_PAID_TOP > 0, f"HONMONO_DT_PAID_TOP={DT_PAID_TOP}")
    add(
        "allowlist_fail_closed",
        _flag(DT_ALLOWLIST_FAIL_CLOSED),
        f"HONMONO_DT_ALLOWLIST_FAIL_CLOSED={DT_ALLOWLIST_FAIL_CLOSED}",
    )

    api = (os.environ.get("HONMONO_API_URL") or os.environ.get("HONMONO_REPORT_URL") or "").strip()
    from honmono.dt.allowlist import api_auth_token

    token = api_auth_token()
    add("api_url", bool(api), api or "HONMONO_API_URL unset")
    if not miner:
        add(
            "api_token",
            True,
            (
                "set (authenticated validator token)"
                if token
                else "unset — permissionless sr25519 permit voting enabled via /v1/dt/receipt (Issue 7)"
            ),
            hard=False,
        )
    else:
        # F15: Miners do not hold a validator API token; HONMONO_API_URL is read-only for them.
        add(
            "api_token",
            True,
            "not required for miners (uses public read endpoints)",
            hard=False,
        )
    miner_repo = (os.environ.get("HONMONO_DT_MINER_HF_REPO") or "").strip()
    from honmono.chain.commitments import MAX_DT2_REPO_CHARS

    repo_len_ok = (not miner_repo) or (len(miner_repo) <= MAX_DT2_REPO_CHARS)
    add(
        "miner_hf_repo",
        (bool(miner_repo) and repo_len_ok) if miner else repo_len_ok,
        (
            f"{miner_repo} ({len(miner_repo)}/{MAX_DT2_REPO_CHARS} chars)"
            if miner_repo and repo_len_ok
            else (
                f"{miner_repo!r} is {len(miner_repo)} chars > {MAX_DT2_REPO_CHARS} max for dt2"
                if miner_repo
                else "HONMONO_DT_MINER_HF_REPO unset — required on miner hosts"
            )
        ),
        hard=bool(miner),
    )
    if miner and miner_repo:
        miner_hf_token = (
            os.environ.get("HONMONO_DT_MINER_HF_TOKEN")
            or os.environ.get("HF_TOKEN")
            or ""
        ).strip()
        add(
            "miner_hf_token",
            bool(miner_hf_token),
            (
                "set"
                if miner_hf_token
                else "HF_TOKEN / HONMONO_DT_MINER_HF_TOKEN unset (required to upload updates)"
            ),
            hard=True,
        )
    if not miner:
        # Review 5 Low (V7): flag missing PoC training corpora on validators.
        from honmono.dt.datasets.registry import available_datasets, data_root

        v_root = data_root()
        v_mounted = available_datasets() if (v_root and Path(v_root).is_dir()) else []
        add(
            "poc_corpora",
            bool(v_mounted),
            (
                f"mounted for PoC: {','.join(v_mounted)}"
                if v_mounted
                else "HONMONO_DATA_ROOT not mounted — PoC will give every miner the 0.25 floor (V7)"
            ),
            hard=False,
        )
    if miner:
        from honmono.dt.datasets.registry import available_datasets, data_root, load_mixed
        from honmono.dt.datasets.types import Split

        root = data_root()
        add(
            "data_root",
            bool(root and Path(root).is_dir()),
            str(root) if root else "HONMONO_DATA_ROOT unset",
            hard=True,
        )
        mounted = available_datasets()
        try:
            n_train = len(load_mixed(split=Split.TRAIN)) if mounted else 0
        except Exception as exc:  # noqa: BLE001
            n_train = 0
            mounted = []
            add("training_corpora", False, f"failed to load train samples: {exc}", hard=True)
        else:
            add(
                "training_corpora",
                n_train > 0,
                (
                    f"{','.join(mounted)} train_samples={n_train}"
                    if n_train
                    else "no train samples under HONMONO_DATA_ROOT"
                ),
                hard=True,
            )
    from honmono.dt.datasets.registry import commercial_only_enabled, noncommercial_mounted

    nc_mounted = noncommercial_mounted()
    commercial_only = commercial_only_enabled()
    if not nc_mounted:
        add(
            "licence_review",
            True,
            f"no non-commercial corpora mounted (commercial_only={commercial_only})",
            hard=False,
        )
    elif commercial_only:
        names = ", ".join(f"{n} ({lic})" for n, lic in nc_mounted)
        add(
            "licence_review",
            True,
            f"commercial_only=True excludes mounted non-commercial packs: {names}",
            hard=False,
        )
    else:
        names = ", ".join(f"{n} ({lic})" for n, lic in nc_mounted)
        add(
            "licence_review",
            False,
            f"non-commercial corpora active without commercial_only: {names} (D13)",
            hard=False,
        )
    from honmono.core.lanes import Lane
    from honmono.dt.datasets.registry import (
        dataset_size_report,
        missing_datasets_for_lane,
        required_datasets_for_lane,
    )

    lane_missing = {
        ln.value: missing_datasets_for_lane(ln)
        for ln in Lane
    }
    complete_lanes = [ln for ln, miss in lane_missing.items() if not miss]
    if complete_lanes:
        detail = f"complete lanes={','.join(complete_lanes)}"
        incomplete = {ln: miss for ln, miss in lane_missing.items() if miss}
        if incomplete:
            detail += " | incomplete=" + "; ".join(
                f"{ln} missing {','.join(miss)}" for ln, miss in incomplete.items()
            )
        add("lane_dataset_coverage", True, detail, hard=False)
        size_issues: list[str] = []
        for ln_name in complete_lanes:
            for ds_name, info in dataset_size_report(ln_name).items():
                if info.get("required") and not info.get("ok"):
                    size_issues.append(
                        f"{ln_name}/{ds_name}: {info['loaded_samples']}<{info['min_samples']}"
                    )
        add(
            "lane_dataset_sizes",
            not size_issues,
            "all mounted lane datasets meet full size minimums"
            if not size_issues
            else "undersized datasets (do not use --smoke): " + ", ".join(size_issues),
            hard=False,
        )
    else:
        req_summary = "; ".join(
            f"{ln.value}({len(required_datasets_for_lane(ln))}): missing {','.join(lane_missing[ln.value])}"
            for ln in Lane
        )
        add("lane_dataset_coverage", False, req_summary, hard=False)

    allow_detail = "skipped"
    allow_ok = True
    if miner:
        # F15: Never tell a miner that the subnet allowlist is "open" simply because the
        # miner lacks a validator token; query public allowlist status if live + API set.
        allow_detail = "managed by API (miners do not sync full allowlist)"
        if live and api:
            try:
                import httpx

                hk = ""
                try:
                    from honmono.chain.wallet import load_hotkey_ss58

                    wname = os.environ.get("HONMONO_WALLET_NAME", "default")
                    whk = os.environ.get("HONMONO_WALLET_HOTKEY", "default")
                    wpath = os.environ.get("HONMONO_WALLET_PATH")
                    hk = load_hotkey_ss58(wname, whk, wpath) or ""
                except Exception:  # noqa: BLE001
                    hk = ""
                if hk:
                    r = httpx.get(
                        f"{api.rstrip('/')}/v1/dt/allowlist/status",
                        params={"hotkey": hk},
                        timeout=8.0,
                    )
                    if r.status_code == 200:
                        body = r.json()
                        approved = bool(body.get("allowed"))
                        mode_s = str(body.get("mode") or "unknown")
                        allow_ok = approved
                        allow_detail = (
                            f"hotkey={hk[:12]}… allowed={approved} mode={mode_s}"
                            if approved
                            else f"hotkey={hk[:12]}… NOT yet approved (mode={mode_s})"
                        )
            except Exception:  # noqa: BLE001
                pass
    else:
        try:
            from honmono.dt.allowlist import resolve_allowlist

            al = resolve_allowlist()
            allow_detail = f"mode={al.mode} keys={len(al.hotkeys)} source={al.source} active={al.active}"
            if al.mode == "allow" and not al.hotkeys and al.source == "api-fail-closed":
                allow_ok = False
                allow_detail += " — locked (API fail-closed)"
        except Exception as exc:  # noqa: BLE001
            allow_ok = False
            allow_detail = f"error: {exc}"
    add("allowlist", allow_ok, allow_detail, hard=False)

    if live:
        try:
            import argparse

            from honmono.cli.common import open_chain

            ns = argparse.Namespace(
                network=os.environ.get("HONMONO_NETWORK") or "test",
                netuid=int(NETUID or TESTNET_NETUID),
                wallet_name=os.environ.get("HONMONO_WALLET_NAME") or "default",
                wallet_hotkey=os.environ.get("HONMONO_WALLET_HOTKEY") or "default",
                wallet_path=os.environ.get("HONMONO_WALLET_PATH") or "",
                endpoint=os.environ.get("HONMONO_ENDPOINT") or None,
                archive_endpoint=os.environ.get("HONMONO_ARCHIVE_ENDPOINT") or None,
                offline_chain=None,
                offline=False,
            )
            chain, _, _ = open_chain(ns, sign=False)
            block = chain.block()
            add("chain_block", True, f"block={block}")
            if not miner:
                # Review 7 Low: If this validator's wallet is the subnet owner, require an HF write
                # token so dg2 is never skipped or announced without an upload.
                try:
                    owner_hk = str(chain.owner_hotkey() or "").strip()
                    if owner_hk:
                        from honmono.chain.wallet import load_wallet

                        w_hk = str(
                            load_wallet(
                                ns.wallet_name, ns.wallet_hotkey, ns.wallet_path,
                            ).hotkey.ss58_address
                        )
                        if w_hk == owner_hk:
                            add(
                                "owner_hf_token",
                                bool(has_hf_token and hf_repo),
                                (
                                    "owner validator has HF write token for dg2 publish"
                                    if (has_hf_token and hf_repo)
                                    else (
                                        "owner validator missing HONMONO_DT_HF_TOKEN / repo — "
                                        "uploads and dg2 announcements will be skipped"
                                    )
                                ),
                                hard=True,
                            )
                except Exception:  # noqa: BLE001
                    pass
                # F3 + Review 6 Low: Read receipts for each lane's CURRENT round (not hardcoded r0)
                # and warn when reporting permit stake is empty or below the 20% publish floor.
                try:
                    from honmono.dt.constants import DT_MIN_QUORUM_STAKE_FRACTION
                    from honmono.dt.report_api import pull_dt_receipts
                    from honmono.dt.sync_global import preferred_round_from_chain

                    snap = chain.snapshot(refresh=True)
                    permits = {
                        str(n.hotkey): float(getattr(n, "stake", 0.0) or 0.0)
                        for n in (getattr(snap, "neurons", None) or [])
                        if bool(getattr(n, "validator_permit", False)) and getattr(n, "hotkey", "")
                    }
                    total_p_stake = sum(max(0.0, v) for v in permits.values())
                    reporting: set[str] = set()
                    rounds_checked: dict[str, int] = {}
                    outdated_peers: dict[str, str] = {}
                    if api and token:
                        for ln in ("scan", "photo", "digital"):
                            cur_round = preferred_round_from_chain(chain, ln)
                            target_r = int(cur_round) if cur_round is not None else 0
                            rounds_checked[ln] = target_r
                            items = pull_dt_receipts(ln, target_r)
                            if not items and target_r > 0:
                                items = pull_dt_receipts(ln, target_r - 1)
                            for item in items:
                                inner = item.get("receipt") if isinstance(item.get("receipt"), dict) else item
                                prop = str(item.get("proposer") or inner.get("proposer") or "")
                                mech = str(inner.get("mechanism") or "")
                                if prop in permits:
                                    reporting.add(prop)
                                    if mech != MECHANISM_DT:
                                        outdated_peers[prop] = mech or "legacy/unset"
                    rep_stake = sum(max(0.0, permits.get(hk, 0.0)) for hk in reporting)
                    share = (rep_stake / total_p_stake) if total_p_stake > 0.0 else 0.0
                    floor_ok = (total_p_stake <= 0.0) or (
                        bool(reporting) and share >= DT_MIN_QUORUM_STAKE_FRACTION
                    )
                    r_desc = ", ".join(f"{k}=r{v}" for k, v in rounds_checked.items()) or "none"
                    add(
                        "reporting_stake",
                        floor_ok,
                        (
                            f"{len(reporting)}/{len(permits)} permit validators reporting "
                            f"({share * 100:.1f}% stake; floor "
                            f"{DT_MIN_QUORUM_STAKE_FRACTION * 100:.0f}%; rounds: {r_desc})"
                        ),
                        hard=False,
                    )
                    if api and token:
                        add(
                            "peer_versions",
                            not outdated_peers,
                            (
                                f"all {len(reporting)} reporting validators on {MECHANISM_DT}"
                                if not outdated_peers
                                else (
                                    f"outdated peers (expect {MECHANISM_DT}): "
                                    + ", ".join(
                                        f"{hk[:10]}={ver}" for hk, ver in sorted(outdated_peers.items())
                                    )
                                )
                            ),
                            hard=False,
                        )
                except Exception as exc:  # noqa: BLE001
                    add("reporting_stake", False, f"unavailable: {exc}", hard=False)
            if miner:
                try:
                    from honmono.chain.wallet import load_wallet
                    from honmono.dt.sync_global import resolve_miner_uid

                    wallet = load_wallet(
                        ns.wallet_name, ns.wallet_hotkey, ns.wallet_path,
                    )
                    hotkey = str(wallet.hotkey.ss58_address)
                    uid = resolve_miner_uid(chain, hotkey)
                    add("registered", True, f"hotkey={hotkey} uid={uid}", hard=True)
                except Exception as exc:  # noqa: BLE001
                    add("registered", False, f"FAILED: {exc}", hard=True)
        except Exception as exc:  # noqa: BLE001
            add("chain_block", False, f"FAILED: {exc}", hard=False)
            if miner:
                add("registered", False, f"FAILED: {exc}", hard=True)

    metrics_port = (os.environ.get("HONMONO_DT_METRICS_PORT") or "9108").strip()
    add("metrics_port", True, f"Prometheus scrape :{metrics_port}/metrics when live loops run")

    return {
        "ok": not hard_fail,
        "hard_fail": hard_fail,
        "checks": checks,
        "summary": {
            "netuid": netuid,
            "backbone": backbone_name(),
            "hf_repo": bool(hf_repo),
            "holdout_ready": bool(holdout_root and secret) or synth,
            "quorum": DT_MERGE_QUORUM,
        },
    }
