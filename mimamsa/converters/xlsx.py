"""
XLSX converter using openpyxl.

Each sheet becomes one HybridPage. All sheets are represented as
mimamsa-table fences (or Markdown prose for tiny sheets).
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


def _cell_value(v: Any) -> Any:
    """Normalise openpyxl cell values: keep None as-is for filtering."""
    return v


class XLSXConverter(Converter):
    def convert(self, raw: RawDocument) -> HybridDocument:
        import openpyxl

        wb = openpyxl.load_workbook(
            io.BytesIO(raw.content), read_only=True, data_only=True
        )
        filename = Path(raw.meta.path).name
        pages: list[HybridPage] = []

        for sheet_index, sheet_name in enumerate(wb.sheetnames, start=1):
            ws = wb[sheet_name]
            breadcrumb = make_breadcrumb(filename, sheet=sheet_name)
            all_rows = list(ws.values)

            if not all_rows:
                content = f"{breadcrumb}\n\n(empty sheet)"
                pages.append(HybridPage(
                    page_number=sheet_index,
                    content=content,
                    has_tables=False,
                    sheet_name=sheet_name,
                ))
                continue

            # First row as headers
            headers = [
                str(h).strip() if h is not None else f"col_{i}"
                for i, h in enumerate(all_rows[0])
            ]

            data_rows: list[dict[str, Any]] = []
            for raw_row in all_rows[1:]:
                row = {}
                for i, val in enumerate(raw_row):
                    key = headers[i] if i < len(headers) else f"col_{i}"
                    row[key] = _cell_value(val)
                # Skip fully empty rows
                if any(v is not None and str(v).strip() for v in row.values()):
                    data_rows.append(row)

            has_tables = False
            if is_small_table(headers, data_rows):
                table_str = to_markdown_table(headers, data_rows)
            else:
                has_tables = True
                schema = infer_schema(headers, data_rows)
                table_str = build_table_fence(sheet_name, headers, data_rows, schema)

            content = f"{breadcrumb}\n\n{table_str}"
            pages.append(HybridPage(
                page_number=sheet_index,
                content=content,
                has_tables=has_tables,
                sheet_name=sheet_name,
            ))

        wb.close()
        return HybridDocument(meta=raw.meta, pages=pages)
