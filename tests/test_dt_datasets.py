"""Fixture-based tests for multi-corpus forgery loaders."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from honmono.core.lanes import Lane
from honmono.dt.datasets import Split, load_mixed, status_report
from honmono.dt.datasets.fantasyid import FantasyIdLoader
from honmono.dt.datasets.rtm import RtmLoader
from honmono.dt.datasets.tsroie import TSroieLoader


def _rgb(path: Path, color: tuple[int, int, int] = (200, 200, 200)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), color).save(path)


def _mask(path: Path, on: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (32, 32), 255 if on else 0).save(path)


def test_rtm_loader(tmp_path: Path):
    root = tmp_path / "rtm"
    _rgb(root / "JPEGImages" / "a.jpg", (10, 10, 10))
    _rgb(root / "JPEGImages" / "b.jpg", (20, 20, 20))
    _mask(root / "SegmentationClass" / "b.png", True)
    (root / "train.txt").write_text("a\nb\n", encoding="utf-8")
    samples = RtmLoader(root).load(Split.TRAIN)
    assert len(samples) == 2
    by_id = {s.sample_id: s for s in samples}
    assert by_id["a"].label == 0
    assert by_id["b"].label == 1
    assert by_id["b"].mask is not None


def test_tsroie_class_folders(tmp_path: Path):
    root = tmp_path / "t_sroie"
    _rgb(root / "authentic" / "r1.jpg")
    _rgb(root / "tampered" / "f1.jpg", (30, 0, 0))
    samples = TSroieLoader(root).load(Split.TRAIN)
    assert {s.label for s in samples} == {0, 1}
    assert all(s.domain.value == "banking" for s in samples)


def test_fantasyid_loader(tmp_path: Path):
    root = tmp_path / "fantasyid"
    _rgb(root / "train" / "bonafide" / "id1.png")
    _rgb(root / "train" / "attack" / "face_swap" / "id2.png", (0, 0, 40))
    samples = FantasyIdLoader(root).load(Split.TRAIN)
    assert len(samples) == 2
    assert any(s.family == "face_swap" for s in samples)


def test_registry_mixed(tmp_path: Path, monkeypatch):
    data = tmp_path / "corpora"
    rtm = data / "rtm"
    _rgb(rtm / "JPEGImages" / "x.jpg")
    (rtm / "train.txt").write_text("x\n", encoding="utf-8")
    ts = data / "t_sroie"
    _rgb(ts / "authentic" / "y.jpg")
    monkeypatch.setenv("HONMONO_DATA_ROOT", str(data))
    report = status_report()
    assert "rtm" in report["available"]
    assert "t_sroie" in report["available"]
    assert "Jason37437/Doc-Protocol-Data" in str(report["huggingface"])
    mixed = load_mixed(lane=Lane.SCAN, split=Split.TRAIN)
    assert len(mixed) >= 2


def test_aiforge_loader(tmp_path: Path):
    from honmono.dt.datasets.aiforge import AiForgeLoader

    root = tmp_path / "aiforge_doc" / "TrainingSet"
    _rgb(root / "authentic" / "0001.png")
    _rgb(root / "images" / "0002.png", (40, 0, 0))
    _mask(root / "masks" / "0002.png", True)
    samples = AiForgeLoader(tmp_path / "aiforge_doc").load(Split.TRAIN)
    assert {s.label for s in samples} == {0, 1}


def test_realtext_pairs_part_masks(tmp_path: Path):
    from honmono.dt.datasets.realtext_v2 import RealTextV2Loader

    root = tmp_path / "realtext_v2"
    _rgb(root / "train" / "image" / "part000" / "GenText_Forensic_00000000.jpg", (20, 20, 20))
    _mask(root / "train" / "mask" / "part000" / "GenText_Forensic_00000000_mask.png", True)
    _rgb(root / "train" / "image" / "part002" / "GenText_Forensic_00002000.png")
    samples = RealTextV2Loader(root).load(Split.TRAIN)
    by_id = {s.sample_id: s for s in samples}
    assert by_id["GenText_Forensic_00000000"].label == 1
    assert by_id["GenText_Forensic_00000000"].mask is not None
    assert by_id["GenText_Forensic_00002000"].label == 0
    assert by_id["GenText_Forensic_00002000"].mask is None


def test_hf_catalog_has_no_gdrive():
    from honmono.dt.datasets.hf_catalog import HF_CORPORA

    for corpus in HF_CORPORA.values():
        assert "drive.google" not in corpus.repo_id.lower()
        assert "/" in corpus.repo_id  # org/name
        assert corpus.license != "unknown"


def test_d13_commercial_loader_and_commercial_only_gate(tmp_path: Path, monkeypatch):
    import pytest

    from honmono.dt.datasets.hf_pull import pull_all, pull_corpus
    from honmono.dt.doctor import run_dt_doctor

    data = tmp_path / "corpora"
    # Mount one commercial corpus (commercial_digital) and one non-commercial (realtext_v2).
    _rgb(data / "commercial" / "digital" / "authentic" / "a.png")
    _rgb(data / "commercial" / "digital" / "forged" / "f.png", (20, 0, 0))
    _mask(data / "commercial" / "digital" / "masks" / "f.png", True)
    _rgb(data / "realtext_v2" / "train" / "image" / "part002" / "nc.png")
    monkeypatch.setenv("HONMONO_DATA_ROOT", str(data))

    # Commercial-only mode excludes realtext_v2 and loads only commercial_digital.
    monkeypatch.setenv("HONMONO_DT_COMMERCIAL_ONLY", "1")
    samples = load_mixed(lane=Lane.DIGITAL, split=Split.TRAIN)
    assert samples and all(s.dataset == "commercial_digital" for s in samples)
    assert any(s.label == 1 and s.mask is not None for s in samples)

    # Pulling a non-commercial HF pack under commercial-only mode is blocked.
    with pytest.raises(PermissionError):
        pull_corpus("realtext_v2", dest_root=data)
    rep = pull_all(names=["realtext_v2"], dest_root=data)
    assert rep[0]["status"] == "skipped_noncommercial"

    # Doctor passes licence_review when commercial_only excludes NC packs, and fails when off.
    doc_strict = run_dt_doctor()
    lic_strict = next(c for c in doc_strict["checks"] if c["name"] == "licence_review")
    assert lic_strict["ok"] is True

    monkeypatch.setenv("HONMONO_DT_COMMERCIAL_ONLY", "0")
    doc_open = run_dt_doctor()
    lic_open = next(c for c in doc_open["checks"] if c["name"] == "licence_review")
    assert lic_open["ok"] is False
    assert "realtext_v2" in lic_open["detail"]


def _mount_all_photo_datasets(data: Path) -> None:
    # Photo required: commercial_photo, tampered_ic13, rtm, realtext_v2
    _rgb(data / "commercial" / "photo" / "authentic" / "a.png", (210, 210, 210))
    _rgb(data / "commercial" / "photo" / "forged" / "f.png", (20, 20, 20))
    _mask(data / "commercial" / "photo" / "masks" / "f.png", True)

    _rgb(data / "tampered_ic13" / "authentic" / "ic_a.jpg", (210, 210, 210))
    _rgb(data / "tampered_ic13" / "tampered" / "ic_f.jpg", (20, 20, 20))

    _rgb(data / "rtm" / "JPEGImages" / "rtm_a.jpg", (210, 210, 210))
    _rgb(data / "rtm" / "JPEGImages" / "rtm_f.jpg", (20, 20, 20))
    _mask(data / "rtm" / "SegmentationClass" / "rtm_f.png", True)
    (data / "rtm" / "train.txt").write_text("rtm_a\nrtm_f\n", encoding="utf-8")

    _rgb(data / "realtext_v2" / "train" / "image" / "part000" / "rt_f.jpg", (20, 20, 20))
    _mask(data / "realtext_v2" / "train" / "mask" / "part000" / "rt_f_mask.png", True)
    _rgb(data / "realtext_v2" / "train" / "image" / "part002" / "rt_a.png", (210, 210, 210))


def test_commercial_only_defaults_false_even_on_mainnet(monkeypatch):
    from honmono.dt.datasets.registry import commercial_only_enabled, required_datasets_for_lane

    monkeypatch.delenv("HONMONO_DT_COMMERCIAL_ONLY", raising=False)
    monkeypatch.setenv("HONMONO_NETUID", "140")
    assert commercial_only_enabled() is False
    assert set(required_datasets_for_lane(Lane.SCAN)) == {
        "commercial_scan",
        "aiforge_doc",
        "aiforge_doc_v2",
        "t_sroie",
        "rtm",
        "tamperflow",
    }
    assert set(required_datasets_for_lane(Lane.PHOTO)) == {
        "commercial_photo",
        "tampered_ic13",
        "rtm",
        "realtext_v2",
    }
    assert set(required_datasets_for_lane(Lane.DIGITAL)) == {
        "commercial_digital",
        "realtext_v2",
        "rtm",
        "ostf",
        "aiforge_doc",
    }


def test_tamperflow_loader_metadata_and_aiforge_v2_name(tmp_path: Path, monkeypatch):
    import json

    from honmono.dt.datasets.registry import build_loaders
    from honmono.dt.datasets.tamperflow import TamperFlowLoader

    tf = tmp_path / "tamperflow"
    _rgb(tf / "images" / "kriyam_0001_C0.png", (20, 20, 20))
    _rgb(tf / "images" / "kriyam_0002_C0.png", (220, 220, 220))
    rows = [
        {
            "file_name": "images/kriyam_0001_C0.png",
            "id": "kriyam_0001",
            "tier": "C0",
            "is_authentic": False,
            "tamper_types": ["splice"],
        },
        {
            "file_name": "images/kriyam_0002_C0.png",
            "id": "kriyam_0002",
            "tier": "C0",
            "is_authentic": True,
            "tamper_types": [],
        },
    ]
    (tf / "metadata.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    samples = TamperFlowLoader(tf).load(Split.TRAIN)
    assert len(samples) == 2
    by_id = {s.sample_id: s for s in samples}
    assert by_id["kriyam_0001_C0"].label == 1
    assert by_id["kriyam_0001_C0"].family == "splice"
    assert by_id["kriyam_0002_C0"].label == 0

    # Verify aiforge_doc_v2 reports dataset="aiforge_doc_v2", not "aiforge_doc".
    af2 = tmp_path / "aiforge_doc_v2" / "TrainingSet"
    _rgb(af2 / "authentic" / "a.png")
    monkeypatch.setenv("HONMONO_DATA_ROOT", str(tmp_path))
    v2_samples = build_loaders()["aiforge_doc_v2"].load(Split.TRAIN)
    assert v2_samples and all(s.dataset == "aiforge_doc_v2" for s in v2_samples)


def test_miner_requires_all_lane_datasets_and_records_manifest(tmp_path: Path, monkeypatch):
    from honmono.dt.miner_loop import run_miner_window
    from honmono.dt.state import init_global
    from honmono.dt.store import FileStore
    from honmono.dt.update import load_update
    from honmono.dt.windows import WindowConfig

    data = tmp_path / "corpora"
    # Mount only 1 of 4 photo datasets -> miner MUST refuse to train/submit.
    _rgb(data / "tampered_ic13" / "authentic" / "ic_a.jpg")
    monkeypatch.setenv("HONMONO_DATA_ROOT", str(data))
    monkeypatch.setenv("HONMONO_DT_ALLOW_SYNTHETIC", "0")
    monkeypatch.setenv("HONMONO_DT_REQUIRE_ALL_LANE_DATASETS", "1")
    monkeypatch.setenv("HONMONO_DT_COMMERCIAL_ONLY", "0")

    store = FileStore(tmp_path / "store")
    seed_dir = tmp_path / "seed"
    init_global(Lane.PHOTO, seed_dir, seed=7)
    store.put_global(Lane.PHOTO.value, 0, seed_dir)
    cfg = WindowConfig(window_blocks=100, update_blocks=10, put_blocks=60, reveal_blocks=10)

    rep_missing = run_miner_window(
        store=store, lane=Lane.PHOTO, hotkey="hk_partial", uid=1, block=15, window_cfg=cfg, steps=1,
    )
    assert rep_missing["status"] == "error"
    assert rep_missing["reason"] == "missing_lane_datasets"
    assert "commercial_photo" in rep_missing["missing_datasets"]
    assert "realtext_v2" in rep_missing["missing_datasets"]
    assert "rtm" in rep_missing["missing_datasets"]

    # Mounting all 4 Photo datasets with tiny 2-image fake folders MUST be blocked by size check!
    _mount_all_photo_datasets(data)
    monkeypatch.delenv("HONMONO_DT_ALLOW_SMALL_DATASETS", raising=False)
    rep_small = run_miner_window(
        store=store, lane=Lane.PHOTO, hotkey="hk_small", uid=1, block=15, window_cfg=cfg, steps=1,
    )
    assert rep_small["status"] == "error"
    assert rep_small["reason"] == "missing_lane_datasets"
    assert "realtext_v2" in rep_small["undersized_datasets"]
    assert "commercial_photo" in rep_small["undersized_datasets"]

    # With CI small-dataset flag enabled, miner trains & records counts + fingerprints + steps.
    monkeypatch.setenv("HONMONO_DT_ALLOW_SMALL_DATASETS", "1")
    rep_ok = run_miner_window(
        store=store, lane=Lane.PHOTO, hotkey="hk_full", uid=1, block=15, window_cfg=cfg, steps=20,
    )
    assert rep_ok["status"] == "ok"
    assert set(rep_ok["datasets"]) == {"commercial_photo", "tampered_ic13", "rtm", "realtext_v2"}
    assert rep_ok["train_steps"] == 20
    assert rep_ok["effective_samples"] > 0
    upd = load_update(store._update_dir(Lane.PHOTO.value, 0, "hk_full"))  # noqa: SLF001
    assert set(upd.manifest.datasets or ()) == {
        "commercial_photo", "tampered_ic13", "rtm", "realtext_v2",
    }
    assert upd.manifest.dataset_counts and upd.manifest.dataset_counts["realtext_v2"] >= 2
    assert upd.manifest.dataset_fingerprints and "realtext_v2" in upd.manifest.dataset_fingerprints


def test_validator_skips_evaluation_for_incomplete_datasets(tmp_path: Path, monkeypatch):
    import honmono.dt.validator_loop as vloop
    from honmono.dt.data import synthetic_task_batches
    from honmono.dt.datasets.registry import required_datasets_for_lane
    from honmono.dt.state import init_global
    from honmono.dt.store import FileStore
    from honmono.dt.train_local import train_local
    from honmono.dt.windows import WindowConfig

    monkeypatch.setenv("HONMONO_DT_COMMERCIAL_ONLY", "0")
    monkeypatch.setenv("HONMONO_DT_REQUIRE_ALL_LANE_DATASETS", "1")
    monkeypatch.setenv("HONMONO_ALLOWLIST_MODE", "open")
    monkeypatch.delenv("HONMONO_DT_ALLOW_SMALL_DATASETS", raising=False)

    store = FileStore(tmp_path / "store")
    seed_dir = tmp_path / "seed"
    gstate = init_global(Lane.PHOTO, seed_dir, seed=13)
    store.put_global(Lane.PHOTO.value, 0, seed_dir)

    batches = synthetic_task_batches(Lane.PHOTO, n=4, batch=2, size=64, seed=42, signal_strength=0.9)
    full_photo_counts = {
        "commercial_photo": 128,
        "tampered_ic13": 589,
        "rtm": 13979,
        "realtext_v2": 13500,
    }
    # Miner A: missing datasets.
    upd_a_dir = tmp_path / "upd_a"
    train_local(gstate, batches, out=upd_a_dir, hotkey="hk_partial", steps=20, datasets=["rtm"])
    store.put_update(Lane.PHOTO.value, 0, "hk_partial", upd_a_dir)

    # Miner C: declares all datasets, but uses --smoke / undersized sample counts!
    upd_c_dir = tmp_path / "upd_c"
    train_local(
        gstate,
        batches,
        out=upd_c_dir,
        hotkey="hk_smoke",
        steps=20,
        datasets=required_datasets_for_lane(Lane.PHOTO),
        dataset_counts={
            "commercial_photo": 128,
            "tampered_ic13": 589,
            "rtm": 13979,
            "realtext_v2": 50,  # undersized! (<10000)
        },
    )
    store.put_update(Lane.PHOTO.value, 0, "hk_smoke", upd_c_dir)

    # Miner D: low-capacity frozen-backbone cheater (only tweaks 1 parameter tensor!).
    from honmono.dt.update import save_delta_update

    frozen_local = {k: v.clone() for k, v in gstate.weights.items()}
    first_key = next(k for k in sorted(frozen_local) if frozen_local[k].is_floating_point())
    frozen_local[first_key] = frozen_local[first_key].float() + 0.05
    upd_d_dir = tmp_path / "upd_d"
    save_delta_update(
        upd_d_dir,
        global_state=gstate,
        local=frozen_local,
        hotkey="hk_frozen_backbone",
        datasets=required_datasets_for_lane(Lane.PHOTO),
        dataset_counts=full_photo_counts,
        train_steps=20,
    )
    store.put_update(Lane.PHOTO.value, 0, "hk_frozen_backbone", upd_d_dir)

    # Miner E: under-stepped cheater (only 3 steps < DT_MIN_TRAIN_STEPS=20).
    upd_e_dir = tmp_path / "upd_e"
    train_local(
        gstate,
        batches,
        out=upd_e_dir,
        hotkey="hk_lazy_steps",
        steps=3,
        datasets=required_datasets_for_lane(Lane.PHOTO),
        dataset_counts=full_photo_counts,
    )
    store.put_update(Lane.PHOTO.value, 0, "hk_lazy_steps", upd_e_dir)

    # Miner B: honest full-capacity miner on ALL required full-size Photo datasets.
    upd_b_dir = tmp_path / "upd_b"
    train_local(
        gstate,
        batches,
        out=upd_b_dir,
        hotkey="hk_full",
        steps=20,
        datasets=required_datasets_for_lane(Lane.PHOTO),
        dataset_counts=full_photo_counts,
    )
    store.put_update(Lane.PHOTO.value, 0, "hk_full", upd_b_dir)

    evaluated_hotkeys: list[str] = []
    real_score = vloop.score_update

    def spy_score(*args, **kwargs):
        evaluated_hotkeys.append(str(kwargs.get("hotkey_override") or args[1].manifest.hotkey))
        return real_score(*args, **kwargs)

    monkeypatch.setattr(vloop, "score_update", spy_score)

    cfg = WindowConfig(window_blocks=100, update_blocks=10, put_blocks=60, reveal_blocks=10)
    rep = vloop.run_validator_window(
        store=store,
        lane=Lane.PHOTO,
        block=85,
        window_cfg=cfg,
        peers_path=tmp_path / "peers.json",
        holdout_batches=batches,
        merge_quorum=1,
        require_all_datasets=True,
    )
    # NONE of the gaming miners were ever evaluated; ONLY honest Miner B was evaluated!
    assert evaluated_hotkeys == ["hk_full"]
    assert "hk_partial" in rep["incomplete_datasets"]
    assert "hk_smoke" in rep["undersized_datasets"]
    assert "hk_frozen_backbone" in rep["low_capacity_blocked"]
    assert "hk_lazy_steps" in rep["low_capacity_blocked"]
    assert rep["miner_outcomes"]["hk_partial"]["status"] == "blocked_incomplete_datasets"
    assert rep["miner_outcomes"]["hk_smoke"]["status"] == "blocked_undersized_datasets"
    assert rep["miner_outcomes"]["hk_frozen_backbone"]["status"] == "blocked_low_capacity"
    assert rep["miner_outcomes"]["hk_lazy_steps"]["status"] == "blocked_low_capacity"
    for bad in ("hk_partial", "hk_smoke", "hk_frozen_backbone", "hk_lazy_steps"):
        assert rep["shares"].get(bad, 0.0) == 0.0


def test_per_dataset_holdout_catches_spoofed_single_dataset_miner(tmp_path: Path, monkeypatch):
    import torch

    from honmono.dt.score import score_update_per_dataset
    from honmono.dt.state import init_global
    from honmono.dt.train_local import train_local

    monkeypatch.setenv("HONMONO_DT_BACKBONE", "starter")

    def _balanced_batches(seed: int, *, invert: bool = False) -> list[tuple[torch.Tensor, torch.Tensor]]:
        g = torch.Generator().manual_seed(seed)
        out = []
        for _ in range(4):
            labels = torch.tensor([0.0, 1.0, 0.0, 1.0], dtype=torch.float32)
            pixels = torch.randint(96, 160, (4, 3, 64, 64), generator=g, dtype=torch.uint8)
            for i in range(4):
                is_pos = (labels[i] < 0.5) if invert else (labels[i] >= 0.5)
                if is_pos:
                    pixels[i, :, :32, :32] = 240
                else:
                    pixels[i, :, :32, :32] = 15
            out.append((pixels, labels))
        return out

    gstate = init_global(Lane.SCAN, tmp_path / "g", seed=19)
    ds1 = _balanced_batches(101, invert=False)
    # Dataset 2 has the opposite label correlation -> training ONLY on ds1 will fail ds2!
    ds2_opposite = _balanced_batches(101, invert=True)

    upd = train_local(
        gstate,
        ds1,
        out=tmp_path / "spoof",
        hotkey="hk_spoof",
        steps=20,
        lr=1e-3,
        datasets=["a", "b"],
    )
    scored = score_update_per_dataset(
        gstate,
        upd,
        {"a": ds1, "b": ds2_opposite},
        require_all_slices=True,
    )
    assert scored.score == 0.0
    assert scored.dataset_coverage < 1.0

    # Verify both slices passing yields positive score when trained on both aligned slices.
    ds2_aligned = _balanced_batches(202, invert=False)
    interleaved = [b for pair in zip(ds1, ds2_aligned) for b in pair]
    upd_honest = train_local(
        gstate,
        interleaved,
        out=tmp_path / "honest",
        hotkey="hk_honest",
        steps=24,
        lr=1e-3,
        datasets=["a", "b"],
    )
    scored_honest = score_update_per_dataset(
        gstate,
        upd_honest,
        {"a": ds1, "b": ds2_aligned},
        require_all_slices=True,
    )
    assert scored_honest.dataset_coverage == 1.0
    assert scored_honest.score > 0.0
    assert scored_honest.slice_scores is not None
    # Verify Harmonic Mean aggregation (<= arithmetic mean, strictly penalizes lopsided slices).
    vals = list(scored_honest.slice_scores.values())
    expected_hm = len(vals) / sum(1.0 / v for v in vals)
    assert abs(scored_honest.score - expected_hm) < 1e-9


def test_strict_quality_blocks_false_alarm_spike_and_bal_acc_drop(tmp_path: Path, monkeypatch):
    import honmono.dt.score as score_mod
    from honmono.dt.data import synthetic_task_batches
    from honmono.dt.score import ModelMetrics, score_update_rich
    from honmono.dt.state import init_global
    from honmono.dt.train_local import train_local

    gstate = init_global(Lane.SCAN, tmp_path / "g", seed=7)
    batches = synthetic_task_batches(Lane.SCAN, n=2, batch=2, size=64, seed=5)
    upd = train_local(gstate, batches, out=tmp_path / "u", hotkey="hk_fa", steps=5)

    # Simulate an update that lowers BCE slightly (+0.05) and holds MCC flat,
    # BUT spikes false-alarm rate by +0.10 (exceeding DT_MAX_FA_INCREASE=0.03).
    parent_m = ModelMetrics(bce_loss=0.60, mask_loss=None, mcc=0.50, fa_rate=0.05, balanced_accuracy=0.80)
    after_fa_spike = ModelMetrics(bce_loss=0.55, mask_loss=None, mcc=0.50, fa_rate=0.15, balanced_accuracy=0.80)
    monkeypatch.setattr(score_mod, "_eval_model", lambda _net, _b: after_fa_spike)
    s_fa = score_update_rich(gstate, upd, batches, parent_metrics=parent_m, strict_quality=True)
    assert s_fa.score == 0.0

    # Simulate a balanced-accuracy drop (-0.05 > DT_MAX_BAL_ACC_DROP=0.01) -> zeroed!
    after_bal_drop = ModelMetrics(bce_loss=0.55, mask_loss=None, mcc=0.50, fa_rate=0.05, balanced_accuracy=0.75)
    monkeypatch.setattr(score_mod, "_eval_model", lambda _net, _b: after_bal_drop)
    s_bal = score_update_rich(gstate, upd, batches, parent_metrics=parent_m, strict_quality=True)
    assert s_bal.score == 0.0

    # Honest improvement across BCE, MCC, FA, and Balanced Accuracy -> positive score!
    after_good = ModelMetrics(bce_loss=0.50, mask_loss=None, mcc=0.60, fa_rate=0.04, balanced_accuracy=0.85)
    monkeypatch.setattr(score_mod, "_eval_model", lambda _net, _b: after_good)
    s_good = score_update_rich(gstate, upd, batches, parent_metrics=parent_m, strict_quality=True)
    assert s_good.score > 0.10


def test_redteam_six_security_fixes(tmp_path: Path, monkeypatch):
    import pytest
    import torch

    import honmono.dt.validator_loop as vloop
    from honmono.dt.aggregate import aggregate_updates
    from honmono.dt.data import synthetic_task_batches
    from honmono.dt.datasets.registry import required_datasets_for_lane
    from honmono.dt.score import ContributionScore, score_update
    from honmono.dt.state import init_global
    from honmono.dt.store import FileStore
    from honmono.dt.train_local import train_local
    from honmono.dt.update import save_delta_update
    from honmono.dt.windows import WindowConfig

    monkeypatch.setenv("HONMONO_DT_BACKBONE", "starter")
    monkeypatch.setenv("HONMONO_DT_COMMERCIAL_ONLY", "0")
    monkeypatch.setenv("HONMONO_DT_REQUIRE_ALL_LANE_DATASETS", "1")
    monkeypatch.setenv("HONMONO_ALLOWLIST_MODE", "open")

    store = FileStore(tmp_path / "store")
    seed_dir = tmp_path / "seed"
    gstate = init_global(Lane.PHOTO, seed_dir, seed=29)
    store.put_global(Lane.PHOTO.value, 0, seed_dir)

    full_photo_counts = {
        "commercial_photo": 128,
        "tampered_ic13": 589,
        "rtm": 13979,
        "realtext_v2": 13500,
    }
    full_ds = required_datasets_for_lane(Lane.PHOTO)

    # Fix #2: Frozen-backbone + Gaussian noise sprinkling across all frozen layers MUST still be caught!
    sprinkled = {}
    trainable_keys = [
        k
        for k in sorted(gstate.weights)
        if gstate.weights[k].is_floating_point()
        and not k.endswith(("running_mean", "running_var", "num_batches_tracked"))
    ]
    g = torch.Generator().manual_seed(7)
    for idx, k in enumerate(sorted(gstate.weights)):
        base = gstate.weights[k].clone()
        if k == trainable_keys[-1]:
            sprinkled[k] = base.float() + 2.0  # head-only large update
        elif k in trainable_keys:
            sprinkled[k] = base.float() + 1e-5 * torch.randn(base.shape, generator=g)  # noise sprinkle
        else:
            sprinkled[k] = base
    upd_sprinkle = save_delta_update(
        tmp_path / "sprinkle",
        global_state=gstate,
        local=sprinkled,
        hotkey="hk_sprinkle",
        datasets=full_ds,
        dataset_counts=full_photo_counts,
        train_steps=20,
    )
    ok_cap, msg_cap, _ = vloop._check_update_capacity(gstate, upd_sprinkle)  # noqa: SLF001
    assert ok_cap is False
    assert "top-2" in msg_cap

    # Fix #3: BatchNorm running_var poisoning rejected by capacity, scoring, and aggregation!
    bn_keys = [k for k in gstate.weights if k.endswith("running_var")]
    if bn_keys:
        poisoned = {k: v.clone() for k, v in gstate.weights.items()}
        poisoned[bn_keys[0]] = torch.full_like(poisoned[bn_keys[0]].float(), -5.0)
        upd_bn = save_delta_update(
            tmp_path / "bn_poison",
            global_state=gstate,
            local=poisoned,
            hotkey="hk_bn",
            datasets=full_ds,
            dataset_counts=full_photo_counts,
            train_steps=20,
        )
        ok_bn, msg_bn, _ = vloop._check_update_capacity(gstate, upd_bn)  # noqa: SLF001
        assert ok_bn is False and "running_var" in msg_bn
        batches_small = synthetic_task_batches(Lane.PHOTO, n=2, batch=2, size=64, seed=1)
        with pytest.raises(ValueError, match="running_var"):
            score_update(gstate, upd_bn, batches_small)
        agg = aggregate_updates(
            gstate,
            [upd_bn],
            [ContributionScore("hk_bn", 0.5, 0.7, 0.2)],
            out=tmp_path / "agg_bn",
        )
        assert "hk_bn" in agg.dropped and not agg.used

    # Fix #4: Multi-round replay lookback catches winners from round - 3!
    store.put_round_winner_sketches(
        "scan", 1, digests={"hk_old": "deadbeef"}, projections={"hk_old": [1.0, 0.0]},
    )
    prev_sketches = store.get_prev_round_winner_sketches("scan", 4, lookback_rounds=5)
    assert any(d == "deadbeef" for _, d, _ in prev_sketches)

    # Fix #5: Path traversal sanitized in _update_dir + effective_samples persisted in miner_work!
    safe_dir = store._update_dir("scan", 0, "../../../etc/passwd")  # noqa: SLF001
    assert (store.root / "updates" / "scan" / "r0").resolve() in safe_dir.resolve().parents
    store.save_miner_work(
        "scan", "hk1", 0, weights=gstate.weights, global_digest=gstate.digest,
        steps=20, digest="abc", effective_samples=80,
    )
    work = store.load_miner_work("scan", "hk1", 0, global_digest=gstate.digest)
    assert work is not None and work["meta"]["effective_samples"] == 80

    # Fix #1: Failing PoC zeroes score BEFORE receipt & agreed shares so consensus NEVER pays cheaters!
    batches = synthetic_task_batches(Lane.PHOTO, n=4, batch=2, size=64, seed=9, signal_strength=0.95)
    upd_poc_dir = tmp_path / "upd_poc"
    train_local(
        gstate,
        batches,
        out=upd_poc_dir,
        hotkey="hk_poc_fail",
        steps=20,
        datasets=full_ds,
        dataset_counts=full_photo_counts,
    )
    store.put_update(Lane.PHOTO.value, 0, "hk_poc_fail", upd_poc_dir)
    monkeypatch.setattr(
        vloop,
        "score_update",
        lambda *a, **kw: ContributionScore("hk_poc_fail", 0.25, 0.70, 0.45),
    )
    monkeypatch.setattr(vloop, "_poc_for_update", lambda *a, **kw: 0.0)
    cfg = WindowConfig(window_blocks=100, update_blocks=10, put_blocks=60, reveal_blocks=10)
    rep = vloop.run_validator_window(
        store=store,
        lane=Lane.PHOTO,
        block=85,
        window_cfg=cfg,
        peers_path=tmp_path / "peers_poc.json",
        holdout_batches=batches,
        merge_quorum=1,
        require_all_datasets=True,
    )
    assert rep["scores"]["hk_poc_fail"] == 0.0
    assert rep["shares"].get("hk_poc_fail", 0.0) == 0.0
    assert rep["miner_outcomes"]["hk_poc_fail"]["status"] == "failed_poc"


def test_allowlist_skips_evaluation_and_miner_max_items_caps_memory(tmp_path: Path, monkeypatch):
    import honmono.dt.validator_loop as vloop
    from honmono.dt.data import synthetic_task_batches, training_batches_for_miner_with_meta
    from honmono.dt.state import init_global
    from honmono.dt.store import FileStore
    from honmono.dt.train_local import train_local
    from honmono.dt.windows import WindowConfig

    # Fix #1: Disallowed miner MUST be blocked BEFORE score_update() is ever called.
    monkeypatch.setenv("HONMONO_DT_BACKBONE", "starter")
    monkeypatch.setenv("HONMONO_DT_ALLOWLIST", "hk_allowed")
    monkeypatch.setenv("HONMONO_DT_ALLOWLIST_MODE", "allow")
    monkeypatch.setenv("HONMONO_DT_ALLOWLIST_SYNC", "0")

    store = FileStore(tmp_path / "store")
    gstate = init_global(Lane.SCAN, tmp_path / "seed", seed=3)
    store.put_global(Lane.SCAN.value, 0, tmp_path / "seed")
    batches = synthetic_task_batches(Lane.SCAN, n=4, batch=2, size=64, seed=5)
    for hk in ("hk_allowed", "hk_blocked"):
        d = tmp_path / hk
        train_local(gstate, batches, out=d, hotkey=hk, steps=4)
        store.put_update(Lane.SCAN.value, 0, hk, d)

    scored_hks: list[str] = []
    real_score = vloop.score_update

    def spy_score(*args, **kwargs):
        scored_hks.append(str(kwargs.get("hotkey_override") or args[1].manifest.hotkey))
        return real_score(*args, **kwargs)

    monkeypatch.setattr(vloop, "score_update", spy_score)
    cfg = WindowConfig(window_blocks=100, update_blocks=10, put_blocks=60, reveal_blocks=10)
    rep = vloop.run_validator_window(
        store=store,
        lane=Lane.SCAN,
        block=85,
        window_cfg=cfg,
        peers_path=tmp_path / "peers.json",
        holdout_batches=batches,
        merge_quorum=1,
        require_all_datasets=False,
    )
    assert scored_hks == ["hk_allowed"]
    assert "hk_blocked" in rep["blocked"]
    assert rep["miner_outcomes"]["hk_blocked"]["status"] == "blocked_allowlist"

    # Fix #2: max_items caps decoded items per miner tick (prevents OOM on full datasets).
    data = tmp_path / "corpora"
    for i in range(12):
        _rgb(data / "commercial" / "photo" / "authentic" / f"a{i}.png")
        _rgb(data / "tampered_ic13" / "authentic" / f"ic{i}.jpg")
        _rgb(data / "rtm" / "JPEGImages" / f"r{i}.jpg")
        _rgb(data / "realtext_v2" / "train" / "image" / "part002" / f"rt{i}.png")
    monkeypatch.setenv("HONMONO_DATA_ROOT", str(data))
    monkeypatch.setenv("HONMONO_DT_COMMERCIAL_ONLY", "0")
    monkeypatch.setenv("HONMONO_DT_ALLOW_SMALL_DATASETS", "1")
    b1, ds1, _c1, _f1 = training_batches_for_miner_with_meta(
        Lane.PHOTO, uid=1, round_index=0, batch_size=4, size=32,
        allow_synthetic=False, max_items=8, item_offset=0,
    )
    assert len(ds1) == 4
    total_decoded = sum(int(batch[0].shape[0]) for batch in b1)
    assert total_decoded == 8


def test_label_fixes_realtext_rtm_doc_protocol_and_class_balance(tmp_path: Path):
    from honmono.dt.data import _interleave_balanced
    from honmono.dt.datasets.hf_pull import _promote_doc_protocol
    from honmono.dt.datasets.ic13 import TamperedIc13Loader
    from honmono.dt.datasets.ostf import OstfLoader
    from honmono.dt.datasets.realtext_v2 import RealTextV2Loader
    from honmono.dt.datasets.rtm import RtmLoader
    from honmono.dt.datasets.tsroie import TSroieLoader
    from honmono.starter.common import TrainItem

    # 1) RealText-V2 mismatched partXXX folders (image in part003 -> mask in part002!) + metadata.csv
    rt_root = tmp_path / "realtext_v2"
    _rgb(rt_root / "train" / "image" / "part003" / "GenText_Forensic_00003892.jpg", (30, 30, 30))
    _mask(rt_root / "train" / "mask" / "part002" / "GenText_Forensic_00003892_mask.png", True)
    _rgb(rt_root / "train" / "image" / "part005" / "GenText_Forensic_00005892.png", (230, 230, 230))
    (rt_root / "metadata.csv").write_text(
        "sample_id,language,language_code,type,image_file,mask_file,has_mask\n"
        "GenText_Forensic_00003892,English,en,black,GenText_Forensic_00003892.jpg,GenText_Forensic_00003892_mask.png,True\n"
        "GenText_Forensic_00005892,English,en,white,GenText_Forensic_00005892.png,,False\n",
        encoding="utf-8",
    )
    rt_samples = {s.sample_id: s for s in RealTextV2Loader(rt_root).load(Split.TRAIN)}
    assert rt_samples["GenText_Forensic_00003892"].label == 1
    assert rt_samples["GenText_Forensic_00003892"].mask is not None
    assert rt_samples["GenText_Forensic_00005892"].label == 0
    assert rt_samples["GenText_Forensic_00005892"].mask is None

    # 2) _promote_doc_protocol preserves BOTH train and test splits + RTM/OSTF/IC13/T-SROIE never
    #    load mask PNGs as document images and treat all-zero masks as authentic (0).
    extract = tmp_path / "extract"
    bundle = tmp_path / "data" / "doc_protocol"
    data_root = tmp_path / "data"
    for prefix, stem_tr, stem_te in (
        ("RealTextManipulation", "cpmv_1", "cpmv_2"),
        ("OSTF", "srnet_1", "srnet_2"),
        ("T-SROIE", "X5100_1", "X5100_2"),
        ("Tampered-IC13", "ic_1", "ic_2"),
    ):
        _rgb(extract / "cutted_datasets_fakes" / f"{prefix}_train" / "images" / f"{stem_tr}.jpg")
        _mask(extract / "cutted_datasets_fakes" / f"{prefix}_train" / "masks" / f"{stem_tr}.png", True)
        # Include an all-zero mask crop -> MUST be labeled 0 (authentic), never 1!
        _rgb(extract / "cutted_datasets_fakes" / f"{prefix}_train" / "images" / f"{stem_tr}_zero.jpg")
        _mask(extract / "cutted_datasets_fakes" / f"{prefix}_train" / "masks" / f"{stem_tr}_zero.png", False)
        _rgb(extract / "cutted_datasets_fakes" / f"{prefix}_test" / "images" / f"{stem_te}.jpg")
        _mask(extract / "cutted_datasets_fakes" / f"{prefix}_test" / "masks" / f"{stem_te}.png", True)
    bundle.mkdir(parents=True, exist_ok=True)
    _promote_doc_protocol(extract, data_root, bundle)

    for loader_cls, subdir, stem_tr, stem_te in (
        (RtmLoader, "rtm", "cpmv_1", "cpmv_2"),
        (OstfLoader, "ostf", "srnet_1", "srnet_2"),
        (TSroieLoader, "t_sroie", "X5100_1", "X5100_2"),
        (TamperedIc13Loader, "tampered_ic13", "ic_1", "ic_2"),
    ):
        tr = loader_cls(data_root / subdir).load(Split.TRAIN)
        te = loader_cls(data_root / subdir).load(Split.TEST)
        # Exact count = 2 train images (NOT 4 — masks must NEVER be loaded as images!)
        assert len(tr) == 2, f"{subdir} train loaded wrong count: {[s.image for s in tr]}"
        assert len(te) == 1, f"{subdir} test loaded wrong count: {[s.image for s in te]}"
        tr_by_id = {s.sample_id: s for s in tr}
        assert tr_by_id[stem_tr].label == 1 and tr_by_id[stem_tr].mask is not None
        assert tr_by_id[f"{stem_tr}_zero"].label == 0 and tr_by_id[f"{stem_tr}_zero"].mask is None
        assert te[0].sample_id == stem_te and te[0].label == 1

    # 3) _interleave_balanced enforces exact 50/50 authentic/forged balance even when 4/5 corpora are forged-only.
    groups = {
        "aiforge_doc": [TrainItem(tmp_path / f"a{i}.png", 0) for i in range(4)]
        + [TrainItem(tmp_path / f"f{i}.png", 1) for i in range(4)],
        "t_sroie": [TrainItem(tmp_path / f"ts{i}.jpg", 1) for i in range(10)],
        "rtm": [TrainItem(tmp_path / f"rtm{i}.jpg", 1) for i in range(10)],
        "aiforge_doc_v2": [TrainItem(tmp_path / f"v2_{i}.png", 1) for i in range(10)],
    }
    balanced = _interleave_balanced(groups, seed=42)
    labels = [it.label for it in balanced]
    assert labels.count(0) == labels.count(1)
    # Every 4-item batch is exactly 2 authentic + 2 forged!
    for i in range(0, len(labels) - 3, 4):
        chunk = labels[i : i + 4]
        assert chunk.count(0) == 2 and chunk.count(1) == 2


def test_perf_mask_cache_metadata_skip_and_max_batches(tmp_path: Path, monkeypatch):
    import honmono.dt.data as data_mod
    import honmono.dt.datasets.base as base_mod
    import honmono.dt.datasets.realtext_v2 as rtv2_mod
    from honmono.dt.constants import DT_POC_BATCHES
    from honmono.dt.data import batches_from_items
    from honmono.dt.datasets.base import _mask_is_all_zero_cached, mask_is_all_zero
    from honmono.dt.datasets.realtext_v2 import RealTextV2Loader
    from honmono.starter.common import TrainItem

    # Default DT_POC_BATCHES raised from 4 -> 16 (32 pages per dataset & group).
    assert DT_POC_BATCHES >= 16

    # 1) mask_is_all_zero is cached so repeated checks open the mask file only once.
    _mask_is_all_zero_cached.cache_clear()
    mask_path = tmp_path / "m1.png"
    _mask(mask_path, True)
    assert mask_is_all_zero(mask_path) is False
    info_1 = _mask_is_all_zero_cached.cache_info()
    assert mask_is_all_zero(mask_path) is False
    info_2 = _mask_is_all_zero_cached.cache_info()
    assert info_2.hits == info_1.hits + 1

    # 2) RealText-V2 skips calling mask_is_all_zero when metadata.csv provides the label.
    rt_root = tmp_path / "rt"
    _rgb(rt_root / "train" / "image" / "part000" / "s1.jpg", (20, 20, 20))
    _mask(rt_root / "train" / "mask" / "part000" / "s1_mask.png", True)
    (rt_root / "metadata.csv").write_text(
        "sample_id,type,image_file,mask_file,has_mask\n"
        "s1,black,s1.jpg,s1_mask.png,True\n",
        encoding="utf-8",
    )
    calls = {"n": 0}

    def _boom(_path):
        calls["n"] += 1
        return base_mod.mask_is_all_zero(_path)

    monkeypatch.setattr(rtv2_mod, "mask_is_all_zero", _boom)
    samples = RealTextV2Loader(rt_root).load(Split.TRAIN)
    assert len(samples) == 1 and samples[0].label == 1 and samples[0].mask is not None
    assert calls["n"] == 0

    # 3) batches_from_items(max_batches=...) stops decoding images early.
    items: list[TrainItem] = []
    for i in range(20):
        p = tmp_path / "imgs" / f"i{i}.png"
        _rgb(p, (i * 10 % 255, 100, 100))
        items.append(TrainItem(p, i % 2))
    decoded = {"n": 0}
    orig_load = data_mod._load_item_tensor

    def _spy_load(*args, **kwargs):
        decoded["n"] += 1
        return orig_load(*args, **kwargs)

    monkeypatch.setattr(data_mod, "_load_item_tensor", _spy_load)
    batches = batches_from_items(items, batch_size=4, size=32, seed=1, max_batches=2)
    assert len(batches) == 2
    assert decoded["n"] == 8


def test_pull_corpus_completion_marker_and_rtm_minimum(tmp_path: Path, monkeypatch):
    import sys
    import types

    from honmono.dt.datasets.hf_pull import _COMPLETE_MARKER, pull_corpus
    from honmono.dt.datasets.registry import DATASET_MIN_SAMPLES

    # RTM minimum raised to 10,000 so legacy 3,444-page test-only downloads are rejected.
    assert DATASET_MIN_SAMPLES["rtm"] == 10000

    monkeypatch.setenv("HONMONO_DT_COMMERCIAL_ONLY", "0")
    data = tmp_path / "data"
    monkeypatch.setenv("HONMONO_DATA_ROOT", str(data))
    rt = data / "realtext_v2"
    # Simulate an interrupted/partial download with NO completion marker.
    _rgb(rt / "train" / "image" / "part000" / "x.jpg")

    dl_calls: list[dict] = []

    def _fake_snapshot_download(**kwargs):
        dl_calls.append(kwargs)
        local_dir = Path(kwargs["local_dir"])
        _rgb(local_dir / "train" / "image" / "part000" / "x.jpg")
        _mask(local_dir / "train" / "mask" / "part000" / "x_mask.png", True)
        _rgb(local_dir / "train" / "image" / "part002" / "y.png")
        return str(local_dir)

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.snapshot_download = _fake_snapshot_download
    fake_hub.hf_hub_download = lambda **kw: ""
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    # 1) Partial folder without marker MUST resume (NOT return "cached").
    rep1 = pull_corpus("realtext_v2", dest_root=data, smoke=True)
    assert rep1["status"] == "downloaded"
    assert len(dl_calls) == 1
    assert (rt / _COMPLETE_MARKER).is_file()

    # 2) Repeating smoke pull returns "cached".
    rep2 = pull_corpus("realtext_v2", dest_root=data, smoke=True)
    assert rep2["status"] == "cached"
    assert len(dl_calls) == 1

    # 3) Upgrading from --smoke to full pull MUST NOT return "cached" — it resumes full download!
    rep3 = pull_corpus("realtext_v2", dest_root=data, smoke=False)
    assert rep3["status"] == "downloaded"
    assert len(dl_calls) == 2
    assert "allow_patterns" not in dl_calls[-1]

    # 4) Subsequent full pull returns "cached".
    rep4 = pull_corpus("realtext_v2", dest_root=data, smoke=False)
    assert rep4["status"] == "cached"
    assert len(dl_calls) == 2


def test_authentic_native_crops_break_crop_equals_forged_shortcut(tmp_path: Path):
    import numpy as np

    from honmono.dt.data import batches_from_items
    from honmono.starter.common import TrainItem

    # Create a 128x128 authentic image with a sharp 2px checkerboard in the top-left
    # and uniform gray elsewhere. A full resize to 32x32 blurs the checkerboard toward ~127,
    # while a native 32x32 crop preserves exact 0 and 255 pixel values!
    arr = np.full((128, 128, 3), 128, dtype=np.uint8)
    for y in range(64):
        for x in range(64):
            val = 255 if ((x // 2 + y // 2) % 2 == 0) else 0
            arr[y, x] = (val, val, val)
    img_path = tmp_path / "hi_res_auth.png"
    Image.fromarray(arr, mode="RGB").save(img_path)

    items = [TrainItem(img_path, 0) for _ in range(4)]
    resized_batches = batches_from_items(
        items, batch_size=4, size=32, seed=7, shuffle=False, authentic_crop_frac=0.0,
    )
    cropped_batches = batches_from_items(
        items, batch_size=4, size=32, seed=7, shuffle=False, authentic_crop_frac=1.0,
    )
    resized_px = resized_batches[0][0]
    cropped_px = cropped_batches[0][0]
    assert cropped_px.shape == (4, 3, 32, 32)
    # Native crop preserves crisp 0/255 contrast (much higher std than downscaled full page).
    assert float(cropped_px.float().std()) > float(resized_px.float().std()) + 10.0


def test_missing_splits_and_unlabeled_realtext_test_return_empty(tmp_path: Path):
    from honmono.dt.datasets.ic13 import TamperedIc13Loader
    from honmono.dt.datasets.ostf import OstfLoader
    from honmono.dt.datasets.realtext_v2 import RealTextV2Loader
    from honmono.dt.datasets.rtm import RtmLoader
    from honmono.dt.datasets.tsroie import TSroieLoader

    # 1) Doc-Protocol datasets with train/ + test/ MUST yield 0 for val and holdout!
    for loader_cls, name in (
        (RtmLoader, "rtm"),
        (TSroieLoader, "t_sroie"),
        (OstfLoader, "ostf"),
        (TamperedIc13Loader, "tampered_ic13"),
    ):
        root = tmp_path / name
        _rgb(root / "train" / "images" / "tr1.jpg")
        _mask(root / "train" / "masks" / "tr1.png", True)
        _rgb(root / "test" / "images" / "te1.jpg")
        _mask(root / "test" / "masks" / "te1.png", True)

        loader = loader_cls(root)
        assert len(loader.load(Split.TRAIN)) == 1
        assert len(loader.load(Split.TEST)) == 1
        assert loader.load(Split.VAL) == []
        assert loader.load(Split.HOLDOUT) == []

    # 2) RealText-V2: val/holdout yield 0, AND unlabeled test/ yields 0 (never falsely authentic!).
    rt = tmp_path / "realtext_v2"
    _rgb(rt / "train" / "image" / "part000" / "tr_f.jpg")
    _mask(rt / "train" / "mask" / "part000" / "tr_f_mask.png", True)
    _rgb(rt / "train" / "image" / "part002" / "tr_a.png")
    _rgb(rt / "test" / "image" / "part000" / "unlabeled_test_001.jpg")
    (rt / "metadata.csv").write_text(
        "sample_id,type,image_file,mask_file,has_mask\n"
        "tr_f,black,tr_f.jpg,tr_f_mask.png,True\n"
        "tr_a,white,tr_a.png,,False\n",
        encoding="utf-8",
    )
    rt_loader = RealTextV2Loader(rt)
    assert len(rt_loader.load(Split.TRAIN)) == 2
    assert rt_loader.load(Split.TEST) == []
    assert rt_loader.load(Split.VAL) == []
    assert rt_loader.load(Split.HOLDOUT) == []


def test_scaling_skip_poc_on_zero_shard_cache_and_post_gate_subsample(tmp_path: Path, monkeypatch):
    import honmono.dt.constants as const_mod
    import honmono.dt.data as data_mod
    import honmono.dt.datasets as ds_mod
    import honmono.dt.validator_loop as vloop
    from honmono.dt.data import assign_shard, poc_batches_by_dataset_for_uid, synthetic_task_batches
    from honmono.dt.datasets.registry import required_datasets_for_lane
    from honmono.dt.score import ContributionScore
    from honmono.dt.state import init_global
    from honmono.dt.store import FileStore
    from honmono.dt.train_local import train_local
    from honmono.dt.windows import WindowConfig

    # 1) scoring_params_digest binds eval_subsample.
    base_digest = const_mod.scoring_params_digest()
    monkeypatch.setattr(const_mod, "DT_EVAL_SUBSAMPLE", 25)
    assert const_mod.scoring_params_digest() != base_digest
    monkeypatch.setattr(const_mod, "DT_EVAL_SUBSAMPLE", 0)

    # 2) Shard-level PoC cache: two UIDs sharing the same shard decode & walk corpus only once!
    data = tmp_path / "corpora"
    for i in range(40):
        _rgb(data / "commercial" / "photo" / "authentic" / f"ca{i}.png")
        _rgb(data / "tampered_ic13" / "authentic" / f"ic{i}.jpg")
        _rgb(data / "rtm" / "train" / "images" / f"rtm{i}.jpg")
        _mask(data / "rtm" / "train" / "masks" / f"rtm{i}.png", True)
        _rgb(data / "realtext_v2" / "train" / "image" / "part002" / f"rt{i}.png")
    monkeypatch.setenv("HONMONO_DATA_ROOT", str(data))
    monkeypatch.setenv("HONMONO_DT_COMMERCIAL_ONLY", "0")

    # Find two distinct UIDs that map to the same assigned shard for round 0.
    uid1 = 1
    target_shard = assign_shard(uid1, 0)
    uid2 = next(u for u in range(2, 200) if assign_shard(u, 0) == target_shard)

    load_calls = {"n": 0}
    orig_load_corpus = ds_mod.load_corpus

    def _spy_load_corpus(name, split=Split.TRAIN):
        load_calls["n"] += 1
        return orig_load_corpus(name, split)

    monkeypatch.setattr(ds_mod, "load_corpus", _spy_load_corpus)
    corpus_cache: dict[str, list] = {}
    shard_cache: dict[tuple, list] = {}
    p1 = poc_batches_by_dataset_for_uid(
        Lane.PHOTO, uid=uid1, round_index=0, size=32, n_batches_per_dataset=1,
        corpus_cache=corpus_cache, shard_batch_cache=shard_cache,
    )
    first_loads = load_calls["n"]
    p2 = poc_batches_by_dataset_for_uid(
        Lane.PHOTO, uid=uid2, round_index=0, size=32, n_batches_per_dataset=1,
        corpus_cache=corpus_cache, shard_batch_cache=shard_cache,
    )
    assert first_loads == len(ds_mod.LANE_CORPORA[Lane.PHOTO])
    assert load_calls["n"] == first_loads  # zero extra disk walks for second miner!
    # Assigned shard tensors are reused directly (same cached list object!).
    assert p1["rtm"][0] is p2["rtm"][0]

    # 3) Skip PoC for score <= 0 AND subsample AFTER incomplete-dataset gate!
    monkeypatch.setenv("HONMONO_DT_BACKBONE", "starter")
    monkeypatch.setenv("HONMONO_ALLOWLIST_MODE", "open")
    monkeypatch.delenv("HONMONO_DT_ALLOW_SMALL_DATASETS", raising=False)
    monkeypatch.setattr(vloop, "DT_EVAL_SUBSAMPLE", 2)

    import torch

    from honmono.dt.update import save_delta_update

    store = FileStore(tmp_path / "store")
    gstate = init_global(Lane.PHOTO, tmp_path / "seed", seed=13)
    store.put_global(Lane.PHOTO.value, 0, tmp_path / "seed")
    batches_good = synthetic_task_batches(Lane.PHOTO, n=4, batch=2, size=64, seed=42, signal_strength=0.9)
    full_ds = required_datasets_for_lane(Lane.PHOTO)
    full_counts = {
        "commercial_photo": 128,
        "tampered_ic13": 589,
        "rtm": 13979,
        "realtext_v2": 13500,
    }
    # 5 incomplete spam miners + 2 valid miners: subsample=2 MUST evaluate BOTH valid miners!
    for i in range(5):
        d = tmp_path / f"spam_{i}"
        train_local(gstate, batches_good, out=d, hotkey=f"hk_spam_{i}", steps=20, datasets=["rtm"])
        store.put_update(Lane.PHOTO.value, 0, f"hk_spam_{i}", d)

    for hk, seed_val in (("hk_good", 101), ("hk_zero", 202)):
        gen = torch.Generator().manual_seed(seed_val)
        local_w = {}
        for k, v in gstate.weights.items():
            if v.is_floating_point() and not k.endswith(("running_mean", "running_var", "num_batches_tracked")):
                noise = torch.randn(v.shape, generator=gen, dtype=torch.float32)
                # Normalize each layer delta to equal L2 so all layers are active and top-2 energy is low.
                noise = noise / (float(noise.norm().item()) + 1e-8) * 0.02
                local_w[k] = v.float() + noise
            else:
                local_w[k] = v.clone()
        d = tmp_path / hk
        save_delta_update(
            d,
            global_state=gstate,
            local=local_w,
            hotkey=hk,
            datasets=full_ds,
            dataset_counts=full_counts,
            train_steps=20,
        )
        store.put_update(Lane.PHOTO.value, 0, hk, d)

    def _fake_score(_gs, upd, _hb, **kw):
        hk = str(kw.get("hotkey_override") or upd.manifest.hotkey)
        sc = 0.25 if hk == "hk_good" else 0.0
        return ContributionScore(hk, sc, 0.70, 0.70 - sc)

    poc_called: list[str] = []

    def _spy_poc(_gs, _upd, **kw):
        poc_called.append(str(kw.get("committing_hotkey")))
        return 1.0

    monkeypatch.setattr(vloop, "score_update", _fake_score)
    monkeypatch.setattr(vloop, "_poc_for_update", _spy_poc)

    cfg = WindowConfig(window_blocks=100, update_blocks=10, put_blocks=60, reveal_blocks=10)
    rep = vloop.run_validator_window(
        store=store,
        lane=Lane.PHOTO,
        block=85,
        window_cfg=cfg,
        peers_path=tmp_path / "peers.json",
        holdout_batches=batches_good,
        merge_quorum=1,
        require_all_datasets=True,
    )
    # Post-gate subsample evaluated BOTH valid miners (none of the 5 spammers consumed a slot).
    assert set(rep["scores"].keys()) == {"hk_good", "hk_zero"}
    # PoC ran ONLY on hk_good (positive score) and was skipped for hk_zero!
    assert poc_called == ["hk_good"]
    assert rep["miner_outcomes"]["hk_zero"]["status"] == "non_positive_score"
