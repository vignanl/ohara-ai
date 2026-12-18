"""
DOCX converter using python-docx.

Iterates the document body in XML order, preserving the interleaving of
paragraphs and tables. Heading styles (Heading 1/2/3) become # / ## / ###.
Tables use mimamsa-table fences (or Markdown prose for small ones).
DOCX has no concept of pages so the entire document becomes one HybridPage.
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Any

from mimamsa.converters.base import Converter
from mimamsa.converters.schema import infer_schema
from mimamsa.converters._utils import (
    build_table_fence, is_small_table, to_markdown_table, make_breadcrumb,
)
from mimamsa.models import RawDocument, HybridDocument, HybridPage


def _iter_block_items(doc: Any):
    """Yield Paragraph and Table objects in document body order."""
    from docx.oxml.ns import qn
    from docx.text.paragraph import Paragraph
    from docx.table import Table

    for child in doc.element.body:
        if child.tag == qn("w:p"):
            yield Paragraph(child, doc)
        elif child.tag == qn("w:tbl"):
            yield Table(child, doc)


def _heading_prefix(style_name: str) -> str:
    if "Heading 1" in style_name:
        return "# "
    if "Heading 2" in style_name:
        return "## "
    if "Heading 3" in style_name:
        return "### "
    return ""


def _extract_table(table: Any) -> tuple[list[str], list[dict[str, Any]]]:
    rows = list(table.rows)
    if not rows:
        return [], []

    headers = [cell.text.strip() for cell in rows[0].cells]
    if not any(headers):
        return [], []

    # Deduplicate blank headers
    seen: dict[str, int] = {}
    deduped: list[str] = []
    for h in headers:
        h = h or "col"
        if h in seen:
            seen[h] += 1
            deduped.append(f"{h}_{seen[h]}")
        else:
            seen[h] = 0
            deduped.append(h)
    headers = deduped

    data_rows: list[dict[str, Any]] = []
    for row in rows[1:]:
        cells = [cell.text.strip() for cell in row.cells]
        while len(cells) < len(headers):
            cells.append("")
        data_rows.append(dict(zip(headers, cells[: len(headers)])))

    data_rows = [r for r in data_rows if any(v for v in r.values())]
    return headers, data_rows


class DOCXConverter(Converter):
    def convert(self, raw: RawDocument) -> HybridDocument:
        from docx import Document

        doc = Document(io.BytesIO(raw.content))
        filename = Path(raw.meta.path).name
        breadcrumb = make_breadcrumb(filename)

        parts: list[str] = [breadcrumb, ""]
        has_tables = False

        from docx.text.paragraph import Paragraph
        from docx.table import Table

        for block in _iter_block_items(doc):
            if isinstance(block, Paragraph):
                text = block.text.strip()
                if not text:
                    continue
                style_name = block.style.name if block.style else ""
                prefix = _heading_prefix(style_name)
                parts.append(f"{prefix}{text}")
                parts.append("")

            elif isinstance(block, Table):
                headers, rows = _extract_table(block)
                if not headers:
                    continue
                if is_small_table(headers, rows):
                    parts.append(to_markdown_table(headers, rows))
                else:
                    has_tables = True
                    schema = infer_schema(headers, rows)
                    parts.append(build_table_fence(None, headers, rows, schema))
                parts.append("")

        content = "\n".join(parts).strip()
        page = HybridPage(page_number=1, content=content, has_tables=has_tables)
        return HybridDocument(meta=raw.meta, pages=[page])
