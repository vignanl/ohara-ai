from __future__ import annotations

import re
from typing import Literal

from mimamsa.codegen.extractor import needs_computation

SynthesisType = Literal["aggregative", "descriptive", "extractive"]

# Signals that the answer requires multi-source prose synthesis.
_DESCRIPTIVE_STEMS = {
    "summariz",   # summarize, summarizing
    "describ",    # describe, describing
    "highlight",  # highlight, highlights
    "outlin",     # outline, outlining
    "analyz",     # analyze, analyzing
    "explain",    # explain, explaining
    "review",     # review, reviewing
}
_DESCRIPTIVE_WORDS = {"summary", "overview", "recap"}
_DESCRIPTIVE_PHRASES = {
    "tell me about",
    "main points", "key points", "key takeaway",
    "list all", "list every",
    "across all", "across the",
    "break down", "generate a table", "table of",
    "last few months", "last 6", "last six", "last 3", "last three",
    "last 12", "last twelve",
}


def classify_synthesis(query: str) -> SynthesisType:
    """
    Decide the post-retrieval synthesis strategy for a query.

    aggregative  → numerical computation needed (→ code-gen path)
    descriptive  → multi-source prose synthesis (→ structured summary prompt)
    extractive   → single precise fact (→ focused extraction prompt)

    Runs after classify() has already determined the retrieval strategy;
    this router decides HOW to turn retrieved chunks into an answer.
    """
    if needs_computation(query):
        return "aggregative"

    q = query.lower().strip()
    words = re.findall(r"\b\w+\b", q)

    if any(re.search(r"\b" + re.escape(s), q) for s in _DESCRIPTIVE_STEMS):
        return "descriptive"
    if any(w in _DESCRIPTIVE_WORDS for w in words):
        return "descriptive"
    if any(p in q for p in _DESCRIPTIVE_PHRASES):
        return "descriptive"

    return "extractive"
