"""
PDF converter using PyMuPDF.

Per-page strategy:
  1. Find tables via page.find_tables() (PyMuPDF >= 1.23)
  2. Collect non-table text blocks (filtered by bbox overlap)
  3. Interleave text and tables in reading order (top-to-bottom y-coordinate)
  4. Tables with >= 5 rows OR >= 4 cols → mimamsa-table fence
     Smaller tables → Markdown prose
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from mimamsa.converters.base import Converter
from mimamsa.converters.schema import infer_schema
from mimamsa.converters._utils import (
    build_table_fence, is_small_table, to_markdown_table, make_breadcrumb,
)
from mimamsa.models import RawDocument, HybridDocument, HybridPage


def _rect_overlaps(r1: tuple, r2: tuple) -> bool:
    return not (r1[2] <= r2[0] or r1[0] >= r2[2] or r1[3] <= r2[1] or r1[1] >= r2[3])


def _bbox_tuple(bbox: Any) -> tuple[float, float, float, float]:
    """Normalize a PyMuPDF Rect or tuple to a plain 4-float tuple."""
    return (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))


def _extract_table(table: Any) -> tuple[list[str], list[dict[str, Any]]]:
    """Extract headers and rows from a PyMuPDF Table object."""
    raw_rows = table.extract()
    if not raw_rows:
        return [], []

    # Use first row as header; replace None cells with col_N
    headers = [
        str(cell).strip() if cell is not None else f"col_{i}"
        for i, cell in enumerate(raw_rows[0])
    ]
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

    rows: list[dict[str, Any]] = []
    for raw_row in raw_rows[1:]:
        row: dict[str, Any] = {}
        for i, cell in enumerate(raw_row):
            key = headers[i] if i < len(headers) else f"col_{i}"
            row[key] = str(cell).strip() if cell is not None else ""
        rows.append(row)

    # Drop entirely-empty rows
    rows = [r for r in rows if any(v for v in r.values())]
    return headers, rows


class PDFConverter(Converter):
    def convert(self, raw: RawDocument) -> HybridDocument:
        import fitz  # PyMuPDF

        doc = fitz.open(stream=raw.content, filetype="pdf")
        filename = Path(raw.meta.path).name
        total = len(doc)
        pages: list[HybridPage] = []

        for page_num, page in enumerate(doc, start=1):
            breadcrumb = make_breadcrumb(filename, page=page_num, total=total)
            items: list[tuple[float, str, str]] = []  # (y0, type, content)

            # Find tables
            table_bboxes: list[tuple] = []
            try:
                tab_finder = page.find_tables()
                for table in tab_finder.tables:
                    bbox = _bbox_tuple(table.bbox)
                    table_bboxes.append(bbox)
                    headers, rows = _extract_table(table)
                    if not headers:
                        continue
                    if is_small_table(headers, rows):
                        table_str = to_markdown_table(headers, rows)
                    else:
                        schema = infer_schema(headers, rows)
                        table_str = build_table_fence(None, headers, rows, schema)
                    items.append((bbox[1], "table", table_str))
            except Exception:
                pass  # Scanned or malformed pages — fall back to text-only

            # Collect text blocks, skipping those that overlap with table regions
            try:
                for block in page.get_text("blocks"):
                    x0, y0, x1, y1, text, _block_no, block_type = block
                    if block_type != 0:  # Skip images
                        continue
                    text = text.strip()
                    if not text:
                        continue
                    block_bbox = (x0, y0, x1, y1)
                    if any(_rect_overlaps(block_bbox, tb) for tb in table_bboxes):
                        continue
                    items.append((y0, "text", text))
            except Exception:
                pass

            # Sort by vertical reading order
            items.sort(key=lambda x: x[0])

            parts = [breadcrumb, ""]
            has_tables = False
            for _y, item_type, content in items:
                if item_type == "text":
                    parts.append(content)
                else:
                    has_tables = True
                    parts.append(content)
                parts.append("")

            page_content = "\n".join(parts).strip()
            pages.append(HybridPage(
                page_number=page_num,
                content=page_content,
                has_tables=has_tables,
            ))

        doc.close()
        return HybridDocument(meta=raw.meta, pages=pages)
