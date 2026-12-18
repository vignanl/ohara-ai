"""Converter for HTML files using BeautifulSoup."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from mimamsa.converters.base import Converter
from mimamsa.converters._utils import make_breadcrumb
from mimamsa.models import RawDocument, HybridDocument, HybridPage


def _extract_html_table(table_tag: Any) -> tuple[list[str], list[dict[str, Any]]]:
    """Extract headers and rows from a BeautifulSoup <table> element."""
    rows_tags = table_tag.find_all("tr")
    if not rows_tags:
        return [], []

    # Header from <th> cells in first row, or first <td> row
    first_row = rows_tags[0]
    th_cells = first_row.find_all("th")
    if th_cells:
        headers = [th.get_text(strip=True) for th in th_cells]
        data_rows_tags = rows_tags[1:]
    else:
        td_cells = first_row.find_all("td")
        headers = [td.get_text(strip=True) for td in td_cells]
        data_rows_tags = rows_tags[1:]

    if not headers:
        return [], []

    rows: list[dict[str, Any]] = []
    for tr in data_rows_tags:
        cells = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
        while len(cells) < len(headers):
            cells.append("")
        rows.append(dict(zip(headers, cells[: len(headers)])))

    return headers, rows


def soup_to_hybrid(soup: Any, filename: str) -> tuple[str, bool]:
    """
    Convert a BeautifulSoup document to hybrid Markdown.
    Shared by html.py and epub.py.
    Returns (content_string, has_tables).
    """
    from mimamsa.converters.schema import infer_schema
    from mimamsa.converters._utils import build_table_fence, is_small_table, to_markdown_table

    breadcrumb = make_breadcrumb(filename)
    has_tables = False

    body = soup.find("body") or soup

    # Replace each <table> with a placeholder before get_text()
    table_replacements: dict[str, str] = {}
    for i, table_tag in enumerate(body.find_all("table")):
        marker = f"\n\n__MIMAMSA_TABLE_{i}__\n\n"
        table_replacements[f"__MIMAMSA_TABLE_{i}__"] = table_tag
        table_tag.replace_with(marker)

    raw_text = body.get_text("\n", strip=False)

    # Inject table fences at placeholder positions
    for key, table_tag in table_replacements.items():
        headers, rows = _extract_html_table(table_tag)
        if headers:
            if is_small_table(headers, rows):
                replacement = to_markdown_table(headers, rows)
            else:
                has_tables = True
                schema = infer_schema(headers, rows)
                replacement = build_table_fence(None, headers, rows, schema)
        else:
            replacement = ""
        raw_text = raw_text.replace(key, f"\n\n{replacement}\n\n")

    content = f"{breadcrumb}\n\n{raw_text.strip()}"
    return content, has_tables


class HTMLConverter(Converter):
    def convert(self, raw: RawDocument) -> HybridDocument:
        from bs4 import BeautifulSoup

        text = raw.content.decode("utf-8", errors="replace")
        filename = Path(raw.meta.path).name
        soup = BeautifulSoup(text, "lxml")

        content, has_tables = soup_to_hybrid(soup, filename)
        page = HybridPage(page_number=1, content=content, has_tables=has_tables)
        return HybridDocument(meta=raw.meta, pages=[page])
