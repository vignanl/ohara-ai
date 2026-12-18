"""
Column schema inference at parse time.
Runs on the first 20 non-empty rows of each table; no LLM in the path.
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any

_DATE_FORMATS = [
    "%Y-%m-%d",
    "%d/%m/%Y",
    "%m/%d/%Y",
    "%d-%m-%Y",
    "%Y/%m/%d",
    "%d %b %Y",
    "%d %B %Y",
]

_CURRENCY_WORDS = {
    "amount", "price", "cost", "revenue", "expense", "expenses",
    "fee", "charge", "total", "subtotal", "tax", "salary",
    "income", "debit", "credit", "balance", "payment", "spend",
    "budget", "value", "rate",
}
_COUNT_WORDS = {"count", "qty", "quantity", "units", "number", "no", "nos", "num"}
_PERCENT_WORDS = {"percent", "percentage", "pct", "rate", "ratio"}


def _is_date_str(value: str) -> bool:
    for fmt in _DATE_FORMATS:
        try:
            datetime.strptime(value, fmt)
            return True
        except ValueError:
            pass
    try:
        datetime.fromisoformat(value)
        return True
    except ValueError:
        return False


def _is_numeric(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return True
    try:
        float(str(value).replace(",", "").strip())
        return True
    except (ValueError, TypeError):
        return False


def _infer_unit(col_name: str) -> str:
    words = set(re.split(r"[\s_\-/]+", col_name.lower().strip()))
    if words & _CURRENCY_WORDS:
        return "currency amount (numeric)"
    if words & _COUNT_WORDS:
        return "integer count"
    if words & _PERCENT_WORDS:
        return "percentage (0-100)"
    return "numeric"


def infer_schema(headers: list[str], rows: list[dict[str, Any]]) -> dict[str, str]:
    """
    Infer a human-readable type annotation for each column.
    Returns a dict mapping column name → schema description.
    Empty string means ambiguous (no data in sample).
    """
    schema: dict[str, str] = {}
    sample = [r for r in rows[:20] if any(v not in (None, "", "N/A", "n/a") for v in r.values())]

    for col in headers:
        values = [r.get(col) for r in sample if r.get(col) not in (None, "", "N/A", "n/a")]

        if not values:
            schema[col] = ""
            continue

        str_values = [str(v).strip() for v in values]

        if all(_is_date_str(v) for v in str_values):
            schema[col] = "ISO 8601 date string"
            continue

        if all(_is_numeric(v) for v in values):
            schema[col] = _infer_unit(col)
            continue

        unique_vals = set(str_values)
        if len(unique_vals) < 20:
            displayed = sorted(unique_vals)[:10]
            schema[col] = f"one of: {', '.join(displayed)}"
            continue

        schema[col] = "string"

    return schema
