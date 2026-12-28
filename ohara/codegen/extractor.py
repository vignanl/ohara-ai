from __future__ import annotations

import json
import re

from ohara.models import RankedChunk, TableData

_FENCE_RE = re.compile(r"```ohara-table\n(.*?)\n```", re.DOTALL)

# Numerical / aggregative intent. Code-gen is for answers that no single line of a document
# states. "What is the total premium?" is printed on the policy and must be read, not computed.

# These always work across several rows.
_ACROSS_ROWS = re.compile(
    r"\b(?:averag\w*|avg|compar\w*|trends?|highest|lowest|tally|frequency"
    r"|sum of|add up|sum up|differences? between|over time|which (?:month|year)"
    r"|(?:most|least) (?:expensive|common)|(?:ranked|sorted?|grouped?) by|(?:top|bottom) \d+)\b"
)
# These ask for a number that may just as well be printed in the document...
_AMOUNT = re.compile(
    r"\b(?:how (?:much|many)|total\w*|sum|count|number of|percentage|ratio|max(?:imum)?|min(?:imum)?"
    r"|mean|breakdown|increas\w*|decreas\w*)\b"
)
# ...so they also need a sign of several rows: record nouns in the plural, the user's own
# spending, or a stretch of time.
_RECORDS = re.compile(
    r"\b(?:transactions|invoices|payments|bills|expenses|purchases|orders|deposits|withdrawals"
    r"|transfers|debits|credits|refunds|receipts|entries|rows|deductions)\b"
)
_OVER_TIME = re.compile(
    r"\b(?:(?:i|we) (?:\w+ )?(?:spend|spent|pay|paid|earn|earned|save|saved)|spending"
    r"|(?:last|past|previous) (?:\w+ )?(?:days|weeks|months|quarters|years)"
    r"|(?:this|last) year|(?:each|every|per|all) (?:day|week|month|quarter|year)s?)\b"
)
# "How many days of expenses are covered?" counts days, not expenses
_COUNTS_UNITS = re.compile(r"\bhow many (?:minutes|hours|days|weeks|months|years|units)\b")


def extract_tables(chunks: list[RankedChunk]) -> list[TableData]:
    """
    Pull every ohara-table JSON fence from the supplied ranked chunks.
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
    True when the answer has to be worked out over several rows of a table (sum, average,
    ranking, count of records) instead of read from one place.
    """
    q = query.lower()
    if _ACROSS_ROWS.search(q):
        return True
    if not _AMOUNT.search(q):
        return False
    counts_records = _RECORDS.search(q) and not _COUNTS_UNITS.search(q)
    return bool(counts_records or _OVER_TIME.search(q))
