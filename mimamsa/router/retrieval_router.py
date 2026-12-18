from __future__ import annotations

from typing import Literal

from mimamsa.models import HybridDocument

Tier = Literal["T1", "T2", "T3"]


def assign_tier(
    doc: HybridDocument,
    tier1_threshold: int = 2000,
    tier2_threshold: int = 8000,
) -> Tier:
    """
    Assign a chunking tier based on prose token count (mimamsa-table JSON excluded).

    T1 < tier1_threshold  → whole-doc single chunk (short receipts, brief notes)
    T2 < tier2_threshold  → page/sheet-level chunks (medium documents)
    T3 ≥ tier2_threshold  → heading-boundary chunks (long reports, books)
    """
    tokens = doc.prose_token_count
    if tokens < tier1_threshold:
        return "T1"
    if tokens < tier2_threshold:
        return "T2"
    return "T3"
