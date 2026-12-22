"""The detection API rejects a bad upload before a detector ever sees it."""

import os
import textwrap
from io import BytesIO

import pytest
from PIL import Image

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from honmono.api.app import create_app
from honmono.api.decode import MAX_UPLOAD_BYTES, Reject, read_page
from honmono.core.lanes import Lane

# Tests run without Docker; production defaults to the sandbox (M3).
os.environ["HONMONO_API_SANDBOX"] = "local"

INVOICE = b"""%PDF-1.4
1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj
2 0 obj << /Type /Pages /Count 1 /Kids [3 0 R] >> endobj
3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >> endobj
trailer << /Root 1 0 R >>
%%EOF
"""

MODEL = textwrap.dedent(
    """\
    def load_model(weights_path, config):
        class Detector:
            def predict(self, batch):
                return [{"p_fake": float(batch["inputs"].mean()) / 255.0, "source": "mean"}]
        return Detector()
    """
)


def _config(lane: str) -> str:
    return (
        f"name: test-{lane}\nversion: '0'\nlane: {lane}\ndtype: float32\n"
        "preprocessing:\n  size: [32, 32]\n  fit: letterbox\n  scale: uint8\n  layout: nchw\n"
    )


def _package(root, lane: str) -> None:
    folder = root / lane
    folder.mkdir(parents=True)
    (folder / "model.py").write_text(MODEL)
    (folder / "model_config.yaml").write_text(_config(lane))


def _png(color: tuple[int, int, int], size: tuple[int, int] = (16, 16)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def test_a_bad_upload_never_reaches_a_detector():
    with pytest.raises(Reject, match="empty"):
        read_page(b"", Lane.SCAN)
    with pytest.raises(Reject, match="32 MiB"):
        read_page(b"x" * (MAX_UPLOAD_BYTES + 1), Lane.SCAN)
    with pytest.raises(Reject, match="digital"):
        read_page(INVOICE, Lane.SCAN)
    with pytest.raises(Reject, match="not a page"):
        read_page(b"this is not an image", Lane.SCAN)
    image, _vector = read_page(_png((0, 0, 0), (3000, 8)), Lane.PHOTO)
    assert max(image.size) <= 2048


def test_one_page_is_scored_and_a_missing_lane_is_refused(tmp_path):
    _package(tmp_path, "scan")
    _package(tmp_path, "digital")
    with TestClient(create_app(tmp_path)) as client:
        health = client.get("/health").json()
        assert health["ok"] is True
        assert health["lanes"] == {"scan": True, "photo": False, "digital": True}

        page = client.post(
            "/v1/detect", params={"lane": "scan"},
            files={"file": ("page.png", _png((0, 0, 0)), "image/png")},
        )
        assert page.status_code == 200
        body = page.json()
        assert body["lane"] == "scan"
        assert body["p_fake"] == 0.0
        assert body["forged"] is False
        assert body["source"] == "mean"

        pdf = client.post(
            "/v1/detect", params={"lane": "digital"},
            files={"file": ("invoice.pdf", INVOICE, "application/pdf")},
        )
        assert pdf.status_code == 200
        assert pdf.json()["lane"] == "digital"
        assert 0.0 <= pdf.json()["p_fake"] <= 1.0

        wrong = client.post(
            "/v1/detect", params={"lane": "scan"},
            files={"file": ("invoice.pdf", INVOICE, "application/pdf")},
        )
        assert wrong.status_code == 400

        missing = client.post(
            "/v1/detect", params={"lane": "photo"},
            files={"file": ("page.png", _png((255, 255, 255)), "image/png")},
        )
        assert missing.status_code == 503


def test_engine_fails_closed_without_docker(tmp_path, monkeypatch):
    """Docker mode refuses LocalLauncher fallback when docker is missing (N8)."""
    from honmono.api.engine import Unavailable, _launcher_for

    monkeypatch.setenv("HONMONO_API_SANDBOX", "docker")
    monkeypatch.setattr("honmono.api.engine.shutil.which", lambda _: None)
    with pytest.raises(Unavailable, match="docker is not on PATH"):
        _launcher_for(tmp_path)


def test_engine_digest_requires_exact_match(tmp_path, monkeypatch):
    """Configured digest must be the full digest or its first 32 hex chars (N8)."""
    from honmono.api.engine import Unavailable, _Lane
    from honmono.core.lanes import Lane

    _package(tmp_path, "scan")
    monkeypatch.setenv("HONMONO_API_SANDBOX", "local")
    # A short prefix of the real digest must no longer pass.
    monkeypatch.setenv("HONMONO_API_LANE_DIGEST_SCAN", "abcd")
    with pytest.raises(Unavailable, match="does not match"):
        _Lane(tmp_path / "scan", Lane.SCAN)
