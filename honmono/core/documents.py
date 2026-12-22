"""Document kinds an exam must mix.

A detector that only ever saw one country's invoices looks strong and fails
on the next passport. The factory refuses a lane whose sources are that
narrow. These names are the sidecar on each source file, not a model output.
"""

from __future__ import annotations

from typing import Final

DOC_TYPES: Final[tuple[str, ...]] = (
    "invoice",
    "statement",
    "payslip",
    "claim",
    "receipt",
    "contract",
    "form",
    "passport",
    "licence",
    "id_card",
)
DOC_TYPE_SET: Final[frozenset[str]] = frozenset(DOC_TYPES)
MIN_DOC_TYPES: Final[int] = 3
MAX_TYPE_SHARE: Final[float] = 0.50
MIN_COUNTRIES: Final[int] = 2
