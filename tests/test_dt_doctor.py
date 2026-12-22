"""DT doctor checklist."""

from __future__ import annotations


def test_doctor_report_shape(monkeypatch):
    monkeypatch.setenv("HONMONO_NETUID", "737")
    monkeypatch.setenv("HONMONO_DT_HF_REPO", "org/honmono-dt")
    monkeypatch.setenv("HONMONO_DT_HF_TOKEN", "hf_x")
    monkeypatch.setenv("HONMONO_DT_HOLDOUT_ROOT", "/tmp/holdout")
    monkeypatch.setenv("HONMONO_DT_HOLDOUT_SECRET", "secret")
    monkeypatch.setenv("HONMONO_DT_ALLOW_SYNTHETIC", "0")
    monkeypatch.setenv("HONMONO_DT_MERGE_QUORUM", "2")
    monkeypatch.delenv("HONMONO_API_URL", raising=False)
    monkeypatch.delenv("HONMONO_REPORT_URL", raising=False)

    import honmono.core.constants as core_const
    import honmono.dt.constants as dt_const
    import honmono.dt.doctor as doctor_mod

    monkeypatch.setattr(core_const, "NETUID", 737)
    monkeypatch.setattr(dt_const, "DT_HF_REPO", "org/honmono-dt")
    monkeypatch.setattr(dt_const, "DT_HF_TOKEN", "hf_x")
    monkeypatch.setattr(dt_const, "DT_HOLDOUT_ROOT", "/tmp/holdout")
    monkeypatch.setattr(dt_const, "DT_HOLDOUT_SECRET", "secret")
    monkeypatch.setattr(dt_const, "DT_ALLOW_SYNTHETIC_HOLDOUT", "0")
    monkeypatch.setattr(dt_const, "DT_MERGE_QUORUM", 2)
    monkeypatch.setattr(doctor_mod, "NETUID", 737)
    monkeypatch.setattr(doctor_mod, "DT_HF_REPO", "org/honmono-dt")
    monkeypatch.setattr(doctor_mod, "DT_HF_TOKEN", "hf_x")
    monkeypatch.setattr(doctor_mod, "DT_HOLDOUT_ROOT", "/tmp/holdout")
    monkeypatch.setattr(doctor_mod, "DT_HOLDOUT_SECRET", "secret")
    monkeypatch.setattr(doctor_mod, "DT_ALLOW_SYNTHETIC_HOLDOUT", "0")
    monkeypatch.setattr(doctor_mod, "DT_MERGE_QUORUM", 2)

    report = doctor_mod.run_dt_doctor(live=False)
    assert "checks" in report
    assert report["summary"]["netuid"] == 737
    names = {c["name"] for c in report["checks"]}
    assert "hf_repo" in names
    assert "holdout_root" in names
    assert "holdout_n" in names
    assert "merge_quorum" in names
    assert "licence_review" in names
    assert "miner_hf_repo" in names
    licence = next(c for c in report["checks"] if c["name"] == "licence_review")
    assert licence["ok"] is True
    assert licence["hard"] is False

    monkeypatch.delenv("HONMONO_DT_MINER_HF_REPO", raising=False)
    miner_report = doctor_mod.run_dt_doctor(live=False, miner=True)
    miner_repo = next(c for c in miner_report["checks"] if c["name"] == "miner_hf_repo")
    assert miner_repo["hard"] is True
    assert miner_repo["ok"] is False
    holdout = next(c for c in miner_report["checks"] if c["name"] == "holdout_root")
    assert holdout["hard"] is False
    assert holdout["ok"] is True
    data_root = next(c for c in miner_report["checks"] if c["name"] == "data_root")
    assert data_root["hard"] is True
    assert miner_report["ok"] is False
