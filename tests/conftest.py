"""Pytest defaults: keep CI on the small starter backbone for speed/CPU."""

from __future__ import annotations

import os

# Production default is doc_forensic; tests pin starter unless the suite opts in.
os.environ.setdefault("HONMONO_SKIP_DOTENV", "1")
if os.environ.get("HONMONO_DT_TEST_BACKBONE", "").strip().lower() == "doc_forensic":
    os.environ["HONMONO_DT_BACKBONE"] = "doc_forensic"
else:
    os.environ["HONMONO_DT_BACKBONE"] = "starter"
os.environ.setdefault("HONMONO_DT_ALLOW_SYNTHETIC", "1")
os.environ.setdefault("HONMONO_DT_MERGE_QUORUM", "1")
# Unit tests stay on FileStore; live HF env must not leak into CI.
os.environ["HONMONO_DT_HF_REPO"] = ""
os.environ.pop("HONMONO_DT_MINER_HF_REPO", None)
