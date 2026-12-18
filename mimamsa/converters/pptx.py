"""
PPTX converter using python-pptx.
Each slide becomes one HybridPage.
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


def _extract_pptx_table(table: Any) -> tuple[list[str], list[dict[str, Any]]]:
    n_rows = len(table.rows)
    n_cols = len(table.columns)
    if n_rows == 0 or n_cols == 0:
        return [], []

    headers = [table.cell(0, j).text.strip() or f"col_{j}" for j in range(n_cols)]
    rows: list[dict[str, Any]] = []
    for i in range(1, n_rows):
        row = {headers[j]: table.cell(i, j).text.strip() for j in range(n_cols)}
        if any(v for v in row.values()):
            rows.append(row)
    return headers, rows


class PPTXConverter(Converter):
    def convert(self, raw: RawDocument) -> HybridDocument:
        from pptx import Presentation

        prs = Presentation(io.BytesIO(raw.content))
        filename = Path(raw.meta.path).name
        total = len(prs.slides)
        pages: list[HybridPage] = []

        for slide_num, slide in enumerate(prs.slides, start=1):
            breadcrumb = make_breadcrumb(filename, slide=slide_num, total=total)
            parts: list[str] = [breadcrumb, ""]
            has_tables = False

            for shape in slide.shapes:
                if shape.has_text_frame:
                    for para in shape.text_frame.paragraphs:
                        text = para.text.strip()
                        if text:
                            parts.append(text)
                            parts.append("")
                elif shape.has_table:
                    headers, rows = _extract_pptx_table(shape.table)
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
            pages.append(HybridPage(
                page_number=slide_num,
                content=content,
                has_tables=has_tables,
            ))

        return HybridDocument(meta=raw.meta, pages=pages)
