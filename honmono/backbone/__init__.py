"""Shared detector backbones for DT (starter fallback + doc_forensic)."""

from __future__ import annotations

from honmono.backbone.doc_forensic import DocForensicDetector, build_doc_forensic

__all__ = ["DocForensicDetector", "build_doc_forensic"]
