"""Detection API.

    honmono api --package ./submission
    # POST /v1/detect?lane=scan   with the page as the request body file

A caller sends one image, or a PDF on the digital lane. The service decodes
it, then asks the configured detector. The detector process never receives
the file, only the page array and the structure vector.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile

from honmono import __version__
from honmono.api.decode import MAX_UPLOAD_BYTES, Reject
from honmono.api.engine import Engine, Unavailable, root_from_env
from honmono.core.constants import MECHANISM_VERSION
from honmono.core.lanes import Lane


def create_app(root: str | Path | None = None) -> FastAPI:
    chosen = Path(root) if root else root_from_env()
    engine = Engine(chosen)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        engine.close()

    app = FastAPI(title="Honmono", version=__version__, lifespan=lifespan)
    app.state.engine = engine

    @app.get("/health")
    def health() -> dict[str, object]:
        return {
            "ok": True,
            "version": __version__,
            "mechanism": MECHANISM_VERSION,
            "lanes": engine.configured(),
            "telemetry": "Prometheus+Grafana — see docs/telemetry.md (not the HTML /admin stub)",
        }

    @app.get("/v1/dt/model")
    def dt_model() -> dict[str, object]:
        """Describe the detector architecture currently trained / served."""
        import os

        from honmono.dt.canonical import backbone_name

        name = backbone_name()
        catalogs = {
            "starter": {
                "architecture": "starter",
                "params_approx": "1.3M",
                "summary": "Residual CNN + fixed high-pass stem; page logit + mask",
                "production": "Yes for CPU serving; not SOTA under heavy AIGC distortion",
            },
            "doc_forensic": {
                "architecture": "doc_forensic",
                "params_approx": "3.5M",
                "backbone": "timm ConvNeXt-atto (6-ch RGB+high-pass)",
                "summary": "ADCD-inspired dual-head forensic detector for scan/photo/digital",
                "production": "Yes when holdout MCC is strong; full ADCD-Net/DocRes not vendored yet",
            },
        }
        info = dict(catalogs.get(name, catalogs["starter"]))
        info["active"] = name
        info["env"] = os.environ.get("HONMONO_DT_BACKBONE") or name
        return info

    @app.get("/v1/dt/status")
    def dt_status() -> dict[str, object]:
        """Local FileStore / allowlist snapshot for ops probes."""
        import os
        from pathlib import Path

        from honmono.dt.allowlist import load_allowlist
        from honmono.dt.store import FileStore

        root = Path(
            os.environ.get("HONMONO_DT_STORE")
            or os.environ.get("HONMONO_HOME")
            or "/tmp/honmono-live-dt"
        )
        store = FileStore(root)
        lanes = {}
        for lane in ("scan", "photo", "digital"):
            try:
                path = store.get_global(lane)
                meta = path / "global.json"
                digest_file = path / "digest"
                digest = (
                    digest_file.read_text(encoding="utf-8").strip()
                    if digest_file.is_file()
                    else ""
                )
                round_index = None
                if meta.is_file():
                    import json

                    payload = json.loads(meta.read_text(encoding="utf-8"))
                    round_index = payload.get("round", payload.get("round_index"))
                lanes[lane] = {"path": str(path), "digest": digest[:16], "round": round_index}
            except FileNotFoundError:
                lanes[lane] = None
        return {
            "store": str(root),
            "allowlist": load_allowlist().to_dict(),
            "lanes": lanes,
        }

    @app.post("/v1/detect")
    def detect(file: UploadFile, lane: str = "scan") -> dict[str, object]:
        try:
            chosen_lane = Lane.parse(lane)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        data = file.file.read(MAX_UPLOAD_BYTES + 1)
        try:
            return engine.detect(data, chosen_lane)
        except Reject as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Unavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    return app


app = create_app()
