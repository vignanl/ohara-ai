"""Converter for CSV files. The entire file becomes one mimamsa-table fence."""
from __future__ import annotations

import csv
import io
from pathlib import Path

from mimamsa.converters.base import Converter
from mimamsa.converters.schema import infer_schema
from mimamsa.converters._utils import (
    build_table_fence, is_small_table, to_markdown_table, make_breadcrumb,
)
from mimamsa.models import RawDocument, HybridDocument, HybridPage


class CSVConverter(Converter):
    def convert(self, raw: RawDocument) -> HybridDocument:
        text = raw.content.decode("utf-8", errors="replace")
        filename = Path(raw.meta.path).name
        breadcrumb = make_breadcrumb(filename)

        reader = csv.DictReader(io.StringIO(text))
        headers = list(reader.fieldnames or [])
        rows = [dict(r) for r in reader]

        has_tables = False
        if not headers:
            content = f"{breadcrumb}\n\n(empty CSV file)"
        elif is_small_table(headers, rows):
            table_str = to_markdown_table(headers, rows)
            content = f"{breadcrumb}\n\n{table_str}"
        else:
            has_tables = True
            schema = infer_schema(headers, rows)
            fence = build_table_fence(None, headers, rows, schema)
            content = f"{breadcrumb}\n\n{fence}"

        page = HybridPage(page_number=1, content=content, has_tables=has_tables)
        return HybridDocument(meta=raw.meta, pages=[page])
