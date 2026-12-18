"""
Shared utilities for all format converters.
Handles mimamsa-table fence construction, small-table detection,
Markdown table rendering, and fence stripping for embedding.
"""
from __future__ import annotations

import json
import re
from typing import Any

FENCE_OPEN = "```mimamsa-table"
FENCE_CLOSE = "```"

_FENCE_RE = re.compile(r"```mimamsa-table\n.*?\n```", re.DOTALL)


def is_small_table(headers: list[str], rows: list[dict]) -> bool:
    """Small tables (< 5 rows AND < 4 cols) embed better as Markdown prose than JSON."""
    return len(rows) < 5 and len(headers) < 4


def to_markdown_table(headers: list[str], rows: list[dict[str, Any]]) -> str:
    if not headers:
        return ""
    header_row = "| " + " | ".join(str(h) for h in headers) + " |"
    separator = "| " + " | ".join("---" for _ in headers) + " |"
    data_rows = [
        "| " + " | ".join(str(row.get(h, "")) for h in headers) + " |"
        for row in rows
    ]
    return "\n".join([header_row, separator] + data_rows)


def build_table_fence(
    sheet_name: str | None,
    headers: list[str],
    rows: list[dict[str, Any]],
    schema: dict[str, str],
) -> str:
    """Returns the complete ```mimamsa-table ... ``` block as a string."""
    payload = {
        "sheet": sheet_name,
        "headers": headers,
        "rows": rows,
        "schema": schema,
    }
    json_str = json.dumps(payload, indent=2, ensure_ascii=False, default=str)
    return f"{FENCE_OPEN}\n{json_str}\n{FENCE_CLOSE}"


def strip_fences(text: str) -> str:
    """Remove mimamsa-table fence blocks for embedding (prose only)."""
    return _FENCE_RE.sub("", text).strip()


def has_fences(text: str) -> bool:
    return bool(_FENCE_RE.search(text))


def make_breadcrumb(filename: str, page: int | None = None, total: int | None = None,
                    sheet: str | None = None, slide: int | None = None) -> str:
    parts = [f"[Document: {filename}]"]
    if sheet is not None:
        parts.append(f"[Sheet: {sheet}]")
    elif slide is not None and total is not None:
        parts.append(f"[Slide {slide} of {total}]")
    elif page is not None and total is not None:
        parts.append(f"[Page {page} of {total}]")
    return " ".join(parts)
