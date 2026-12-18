"""
Converter for plain text and Markdown files.
Detects Markdown pipe tables and converts them to mimamsa-table fences.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from mimamsa.converters.base import Converter
from mimamsa.converters.schema import infer_schema
from mimamsa.converters._utils import (
    build_table_fence, is_small_table, to_markdown_table, make_breadcrumb,
)
from mimamsa.models import RawDocument, HybridDocument, HybridPage

# Matches a full Markdown pipe table: header row | separator | one or more data rows
_PIPE_TABLE_RE = re.compile(
    r"(\|[^\n]+\|\n\|[-:| ]+\|\n(?:\|[^\n]+\|\n)*)",
    re.MULTILINE,
)


def _parse_pipe_table(table_str: str) -> tuple[list[str], list[dict[str, Any]]]:
    lines = [ln.strip() for ln in table_str.strip().splitlines()]
    if len(lines) < 3:
        return [], []

    def _split_row(line: str) -> list[str]:
        parts = line.split("|")
        return [p.strip() for p in parts if p.strip() != ""]

    headers = _split_row(lines[0])
    # lines[1] is the separator row — skip
    rows: list[dict[str, Any]] = []
    for line in lines[2:]:
        cells = _split_row(line)
        # Pad or trim to header count
        while len(cells) < len(headers):
            cells.append("")
        row = dict(zip(headers, cells[: len(headers)]))
        rows.append(row)

    return headers, rows


class TxtConverter(Converter):
    def convert(self, raw: RawDocument) -> HybridDocument:
        text = raw.content.decode("utf-8", errors="replace")
        filename = Path(raw.meta.path).name
        breadcrumb = make_breadcrumb(filename)

        parts: list[str] = [breadcrumb, ""]
        has_tables = False

        # Split around pipe tables; replace each with fence or keep as Markdown
        last_end = 0
        for m in _PIPE_TABLE_RE.finditer(text):
            prose = text[last_end : m.start()]
            if prose.strip():
                parts.append(prose.rstrip())
                parts.append("")

            headers, rows = _parse_pipe_table(m.group(0))
            if headers:
                if is_small_table(headers, rows):
                    parts.append(to_markdown_table(headers, rows))
                else:
                    has_tables = True
                    schema = infer_schema(headers, rows)
                    parts.append(build_table_fence(None, headers, rows, schema))
                parts.append("")

            last_end = m.end()

        remaining = text[last_end:]
        if remaining.strip():
            parts.append(remaining.rstrip())

        content = "\n".join(parts).strip()
        page = HybridPage(page_number=1, content=content, has_tables=has_tables)
        return HybridDocument(meta=raw.meta, pages=[page])
