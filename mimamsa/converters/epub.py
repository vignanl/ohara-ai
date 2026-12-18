"""
EPUB converter using ebooklib + BeautifulSoup.
Each HTML document item in the EPUB becomes one HybridPage.
ebooklib requires a file path, so content is written to a temp file.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

from mimamsa.converters.base import Converter
from mimamsa.converters.html import soup_to_hybrid
from mimamsa.models import RawDocument, HybridDocument, HybridPage


class EPUBConverter(Converter):
    def convert(self, raw: RawDocument) -> HybridDocument:
        import ebooklib
        from ebooklib import epub
        from bs4 import BeautifulSoup

        filename = Path(raw.meta.path).name

        with tempfile.NamedTemporaryFile(suffix=".epub", delete=False) as f:
            f.write(raw.content)
            tmp_path = f.name

        try:
            book = epub.read_epub(tmp_path, options={"ignore_ncx": True})
        finally:
            os.unlink(tmp_path)

        pages: list[HybridPage] = []
        items = list(book.get_items_of_type(ebooklib.ITEM_DOCUMENT))

        for item_num, item in enumerate(items, start=1):
            try:
                soup = BeautifulSoup(item.get_content(), "lxml")
                content, has_tables = soup_to_hybrid(soup, filename)
                if content.strip():
                    pages.append(HybridPage(
                        page_number=item_num,
                        content=content,
                        has_tables=has_tables,
                    ))
            except Exception:
                continue  # Skip malformed chapters

        if not pages:
            pages = [HybridPage(page_number=1, content=f"[Document: {filename}]\n\n(no content)", has_tables=False)]

        return HybridDocument(meta=raw.meta, pages=pages)
