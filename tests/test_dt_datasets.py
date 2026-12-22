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
