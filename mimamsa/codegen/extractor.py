from __future__ import annotations

import json
import re

from mimamsa.models import RankedChunk, TableData

_FENCE_RE = re.compile(r"```mimamsa-table\n(.*?)\n```", re.DOTALL)

# Numerical / aggregative intent signals.
# A query that matches any of these warrants pandas code-gen over a prose answer.
_AGGREGATIVE_STEMS = {
    # "sum" excluded — startswith("sum") also matches "summarize"
    "total", "averag", "mean", "count", "compar",
    "trend", "highest", "lowest", "maximum", "minimum",
    "percentag", "ratio", "differ", "increas", "decreas",
}
_AGGREGATIVE_PHRASES = {
    "how much", "how many", "which month", "which year",
    # "what is the" / "what was the" omitted — too generic
    "over time",
    "most expensive", "least expensive", "most common", "least common",
    "ranked by", "sort by", "top ", "bottom ",
}
# Exact whole-word matches (not prefix stems, to avoid false positives).
_AGGREGATIVE_WORDS = {"sum", "max", "min", "avg", "tally", "frequency", "breakdown"}


def extract_tables(chunks: list[RankedChunk]) -> list[TableData]:
    """
    Pull every mimamsa-table JSON fence from the supplied ranked chunks.
    Returns one TableData per fence; chunks with no fence are silently skipped.
    """
    tables: list[TableData] = []
    for ranked in chunks:
        chunk = ranked.chunk
        for m in _FENCE_RE.finditer(chunk.text):
            try:
                payload = json.loads(m.group(1))
            except json.JSONDecodeError:
                continue
            tables.append(TableData(
                sheet=payload.get("sheet"),
                headers=payload.get("headers", []),
                rows=payload.get("rows", []),
                schema=payload.get("schema", {}),
                source_path=chunk.metadata.get("source_path", ""),
                chunk_id=chunk.id,
            ))
    return tables


def needs_computation(query: str) -> bool:
    """
    True when the query asks for numerical aggregation or comparison —
    i.e., the answer is better computed than read.
    """
    q = query.lower()
    if any(phrase in q for phrase in _AGGREGATIVE_PHRASES):
        return True
    words = re.findall(r"\b\w+\b", q)
    if any(w in _AGGREGATIVE_WORDS for w in words):
        return True
    # Stem prefix match (e.g. "averag" matches "average", "averaging")
    return any(any(w.startswith(s) for s in _AGGREGATIVE_STEMS) for w in words)
