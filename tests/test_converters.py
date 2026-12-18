"""
Round-trip converter tests for Phase 1.

Each test creates a minimal in-memory document, runs the converter,
and asserts structural invariants:
  - HybridDocument.pages is non-empty
  - has_tables matches whether the document actually contains tables
  - mimamsa-table fences are present and valid JSON when expected
  - prose content is preserved
  - fences are never split (each fence opens and closes in the same page)
"""
from __future__ import annotations

import csv
import io
import json
import re
from datetime import datetime

import pytest

from mimamsa.converters._utils import FENCE_OPEN, FENCE_CLOSE, strip_fences, has_fences
from mimamsa.converters.schema import infer_schema
from mimamsa.models import DocumentMeta, RawDocument, HybridDocument


# ─── helpers ────────────────────────────────────────────────────────────────

def _make_meta(path: str = "test.txt", mime: str = "text/plain") -> DocumentMeta:
    return DocumentMeta(
        id="test-id-001",
        source="local",
        path=path,
        mime_type=mime,
        modified_at=datetime(2024, 1, 1),
        size_bytes=0,
    )


def _make_raw(content: bytes, path: str = "test.txt", mime: str = "text/plain") -> RawDocument:
    return RawDocument(meta=_make_meta(path, mime), content=content)


def _extract_fence_jsons(text: str) -> list[dict]:
    pattern = re.compile(r"```mimamsa-table\n(.*?)\n```", re.DOTALL)
    results = []
    for m in pattern.finditer(text):
        results.append(json.loads(m.group(1)))
    return results


_OPEN_RE = re.compile(r"```mimamsa-table")


def _assert_fence_integrity(doc: HybridDocument) -> None:
    """
    Every ```mimamsa-table open must correspond to exactly one complete,
    parseable fence on the same page. Detects split fences and invalid JSON.
    """
    for page in doc.pages:
        complete = _extract_fence_jsons(page.content)
        raw_opens = len(_OPEN_RE.findall(page.content))
        assert raw_opens == len(complete), (
            f"Page {page.page_number}: {raw_opens} fence opens but "
            f"{len(complete)} complete parseable fences "
            f"(split fence or invalid JSON)"
        )
        for payload in complete:
            assert "headers" in payload
            assert "rows" in payload
            assert "schema" in payload


# ─── schema inference ────────────────────────────────────────────────────────

def test_schema_numeric_currency():
    headers = ["Amount", "Description"]
    rows = [{"Amount": "1200", "Description": "Zepto"}, {"Amount": "3400", "Description": "Bill"}]
    schema = infer_schema(headers, rows)
    assert "currency" in schema["Amount"]
    assert schema["Description"] == "one of: Bill, Zepto"


def test_schema_date_detection():
    headers = ["Date", "Value"]
    rows = [{"Date": "2024-03-01", "Value": "100"}, {"Date": "2024-03-15", "Value": "200"}]
    schema = infer_schema(headers, rows)
    assert "ISO 8601" in schema["Date"]
    assert "numeric" in schema["Value"] or "currency" in schema["Value"]


def test_schema_empty_column():
    headers = ["Col"]
    rows = [{"Col": None}, {"Col": ""}, {"Col": "N/A"}]
    schema = infer_schema(headers, rows)
    assert schema["Col"] == ""  # ambiguous


def test_schema_categorical():
    headers = ["Status"]
    rows = [{"Status": s} for s in ["active", "inactive", "pending"] * 5]
    schema = infer_schema(headers, rows)
    assert "one of:" in schema["Status"]


# ─── TxtConverter ───────────────────────────────────────────────────────────

def test_txt_plain_prose():
    from mimamsa.converters.txt import TxtConverter
    content = b"Hello world.\n\nThis is a test document."
    raw = _make_raw(content)
    doc = TxtConverter().convert(raw)

    assert len(doc.pages) == 1
    assert not doc.has_tables
    assert "Hello world" in doc.full_content
    _assert_fence_integrity(doc)


def test_txt_pipe_table_converted_to_fence():
    from mimamsa.converters.txt import TxtConverter
    content = (
        b"Budget report\n\n"
        b"| Category | Amount | Month |\n"
        b"| --- | --- | --- |\n"
        b"| Groceries | 1200 | March |\n"
        b"| Utilities | 3400 | March |\n"
        b"| Rent | 15000 | March |\n"
        b"| Transport | 800 | March |\n"
        b"| Entertainment | 2000 | March |\n\n"
        b"End of report."
    )
    raw = _make_raw(content)
    doc = TxtConverter().convert(raw)

    assert doc.has_tables
    fences = _extract_fence_jsons(doc.full_content)
    assert len(fences) == 1
    assert fences[0]["headers"] == ["Category", "Amount", "Month"]
    assert len(fences[0]["rows"]) == 5
    _assert_fence_integrity(doc)


def test_txt_small_table_stays_markdown():
    from mimamsa.converters.txt import TxtConverter
    # 2 rows, 2 cols → below small-table threshold (< 5 rows AND < 4 cols)
    content = (
        b"| Name | Value |\n"
        b"| --- | --- |\n"
        b"| A | 1 |\n"
        b"| B | 2 |\n"
    )
    raw = _make_raw(content)
    doc = TxtConverter().convert(raw)
    assert not doc.has_tables
    assert "```mimamsa-table" not in doc.full_content


# ─── CSVConverter ───────────────────────────────────────────────────────────

def test_csv_basic():
    from mimamsa.converters.csv import CSVConverter
    rows = [
        ["Date", "Category", "Amount"],
        ["2024-03-01", "Groceries", "1200"],
        ["2024-03-05", "Utilities", "3400"],
        ["2024-03-12", "Groceries", "2100"],
        ["2024-03-18", "Rent", "15000"],
        ["2024-03-20", "Transport", "800"],
    ]
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerows(rows)
    raw = _make_raw(buf.getvalue().encode(), path="expenses.csv", mime="text/csv")
    doc = CSVConverter().convert(raw)

    assert len(doc.pages) == 1
    assert doc.has_tables
    fences = _extract_fence_jsons(doc.full_content)
    assert len(fences) == 1
    assert fences[0]["headers"] == ["Date", "Category", "Amount"]
    assert len(fences[0]["rows"]) == 5
    schema = fences[0]["schema"]
    assert "ISO 8601" in schema["Date"]
    _assert_fence_integrity(doc)


def test_csv_empty():
    from mimamsa.converters.csv import CSVConverter
    raw = _make_raw(b"", path="empty.csv", mime="text/csv")
    doc = CSVConverter().convert(raw)
    assert not doc.has_tables
    assert "empty" in doc.full_content.lower()


# ─── HTMLConverter ──────────────────────────────────────────────────────────

def test_html_prose_only():
    from mimamsa.converters.html import HTMLConverter
    content = b"<html><body><p>Hello from HTML.</p></body></html>"
    raw = _make_raw(content, path="page.html", mime="text/html")
    doc = HTMLConverter().convert(raw)

    assert len(doc.pages) == 1
    assert not doc.has_tables
    assert "Hello from HTML" in doc.full_content
    _assert_fence_integrity(doc)


def test_html_with_table():
    from mimamsa.converters.html import HTMLConverter
    content = b"""
    <html><body>
    <p>Monthly expenses</p>
    <table>
      <tr><th>Category</th><th>Amount</th><th>Month</th><th>Notes</th></tr>
      <tr><td>Groceries</td><td>1200</td><td>March</td><td>Zepto</td></tr>
      <tr><td>Utilities</td><td>3400</td><td>March</td><td>BESCOM</td></tr>
      <tr><td>Rent</td><td>15000</td><td>March</td><td>landlord</td></tr>
      <tr><td>Transport</td><td>800</td><td>March</td><td>Ola</td></tr>
      <tr><td>Entertainment</td><td>2000</td><td>March</td><td>Netflix</td></tr>
    </table>
    </body></html>
    """
    raw = _make_raw(content, path="page.html", mime="text/html")
    doc = HTMLConverter().convert(raw)

    assert doc.has_tables
    fences = _extract_fence_jsons(doc.full_content)
    assert len(fences) == 1
    assert len(fences[0]["rows"]) == 5
    _assert_fence_integrity(doc)


# ─── PDFConverter ───────────────────────────────────────────────────────────

def test_pdf_text_only(tmp_path):
    import fitz
    from mimamsa.converters.pdf import PDFConverter

    pdf_path = tmp_path / "test.pdf"
    doc_pdf = fitz.open()
    page = doc_pdf.new_page()
    page.insert_text((72, 100), "This is a test PDF document.\nIt has two lines of text.")
    doc_pdf.save(str(pdf_path))
    doc_pdf.close()

    raw = _make_raw(pdf_path.read_bytes(), path=str(pdf_path), mime="application/pdf")
    doc = PDFConverter().convert(raw)

    assert len(doc.pages) >= 1
    assert "test PDF" in doc.full_content
    _assert_fence_integrity(doc)


def test_pdf_page_count(tmp_path):
    import fitz
    from mimamsa.converters.pdf import PDFConverter

    pdf_path = tmp_path / "multipage.pdf"
    doc_pdf = fitz.open()
    for i in range(3):
        p = doc_pdf.new_page()
        p.insert_text((72, 100), f"Page {i + 1} content here.")
    doc_pdf.save(str(pdf_path))
    doc_pdf.close()

    raw = _make_raw(pdf_path.read_bytes(), path=str(pdf_path), mime="application/pdf")
    doc = PDFConverter().convert(raw)

    assert len(doc.pages) == 3
    assert "Page 1 of 3" in doc.pages[0].content
    assert "Page 3 of 3" in doc.pages[2].content
    _assert_fence_integrity(doc)


# ─── DOCXConverter ──────────────────────────────────────────────────────────

def test_docx_prose(tmp_path):
    from docx import Document
    from mimamsa.converters.docx import DOCXConverter

    docx_path = tmp_path / "test.docx"
    d = Document()
    d.add_heading("My Document", level=1)
    d.add_paragraph("This is a paragraph of text.")
    d.add_paragraph("Another paragraph here.")
    d.save(str(docx_path))

    raw = _make_raw(
        docx_path.read_bytes(), path=str(docx_path),
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    )
    doc = DOCXConverter().convert(raw)

    assert len(doc.pages) == 1
    assert "My Document" in doc.full_content
    assert "paragraph of text" in doc.full_content
    assert not doc.has_tables
    _assert_fence_integrity(doc)


def test_docx_with_table(tmp_path):
    from docx import Document
    from mimamsa.converters.docx import DOCXConverter

    docx_path = tmp_path / "with_table.docx"
    d = Document()
    d.add_paragraph("Expense report")
    table = d.add_table(rows=6, cols=3)
    headers = ["Category", "Amount", "Month"]
    data = [
        ("Groceries", "1200", "March"),
        ("Utilities", "3400", "March"),
        ("Rent", "15000", "March"),
        ("Transport", "800", "March"),
        ("Entertainment", "2000", "March"),
    ]
    for j, h in enumerate(headers):
        table.rows[0].cells[j].text = h
    for i, row_data in enumerate(data, start=1):
        for j, val in enumerate(row_data):
            table.rows[i].cells[j].text = val
    d.save(str(docx_path))

    raw = _make_raw(
        docx_path.read_bytes(), path=str(docx_path),
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    )
    doc = DOCXConverter().convert(raw)

    assert doc.has_tables
    fences = _extract_fence_jsons(doc.full_content)
    assert len(fences) == 1
    assert fences[0]["headers"] == ["Category", "Amount", "Month"]
    assert len(fences[0]["rows"]) == 5
    _assert_fence_integrity(doc)


# ─── XLSXConverter ──────────────────────────────────────────────────────────

def test_xlsx_single_sheet(tmp_path):
    import openpyxl
    from mimamsa.converters.xlsx import XLSXConverter

    xlsx_path = tmp_path / "budget.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "March"
    ws.append(["Date", "Category", "Amount"])
    for i in range(5):
        ws.append([f"2024-03-{i+1:02d}", "Groceries", 1000 + i * 100])
    wb.save(str(xlsx_path))

    raw = _make_raw(
        xlsx_path.read_bytes(), path=str(xlsx_path),
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
    doc = XLSXConverter().convert(raw)

    assert len(doc.pages) == 1
    assert doc.pages[0].sheet_name == "March"
    assert doc.has_tables
    fences = _extract_fence_jsons(doc.full_content)
    assert fences[0]["sheet"] == "March"
    assert len(fences[0]["rows"]) == 5
    _assert_fence_integrity(doc)


def test_xlsx_multi_sheet(tmp_path):
    import openpyxl
    from mimamsa.converters.xlsx import XLSXConverter

    xlsx_path = tmp_path / "multi.xlsx"
    wb = openpyxl.Workbook()
    for month in ["Jan", "Feb", "Mar"]:
        ws = wb.create_sheet(title=month)
        ws.append(["Item", "Cost", "Qty", "Total"])
        for i in range(5):
            ws.append([f"Item{i}", 100 * i, i + 1, 100 * i * (i + 1)])
    # Remove default empty sheet
    del wb["Sheet"]
    wb.save(str(xlsx_path))

    raw = _make_raw(
        xlsx_path.read_bytes(), path=str(xlsx_path),
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
    doc = XLSXConverter().convert(raw)

    assert len(doc.pages) == 3
    sheet_names = [p.sheet_name for p in doc.pages]
    assert "Jan" in sheet_names and "Mar" in sheet_names
    _assert_fence_integrity(doc)


# ─── HybridDocument properties ───────────────────────────────────────────────

def test_hybrid_document_prose_token_count():
    from mimamsa.converters.csv import CSVConverter
    rows_data = [["A", "B", "C"]] + [[str(i), str(i * 2), str(i * 3)] for i in range(10)]
    buf = io.StringIO()
    csv.writer(buf).writerows(rows_data)
    raw = _make_raw(buf.getvalue().encode(), path="data.csv", mime="text/csv")
    doc = CSVConverter().convert(raw)

    # prose_token_count must exclude the JSON fence content
    full_words = len(doc.full_content.split())
    prose_words = doc.prose_token_count
    assert prose_words < full_words  # JSON was excluded
    assert prose_words > 0           # breadcrumb text still counted


def test_hybrid_document_full_content_joins_pages():
    from mimamsa.converters.pdf import PDFConverter
    import fitz, tempfile, os

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
        tmp = f.name
    try:
        d = fitz.open()
        for i in range(2):
            p = d.new_page()
            p.insert_text((72, 100), f"Page {i+1} text.")
        d.save(tmp)
        d.close()
        raw = _make_raw(open(tmp, "rb").read(), path=tmp, mime="application/pdf")
        doc = PDFConverter().convert(raw)
        assert len(doc.pages) == 2
        assert "---" in doc.full_content  # page separator
        assert "Page 1 text" in doc.full_content
        assert "Page 2 text" in doc.full_content
    finally:
        os.unlink(tmp)


# ─── fence-aware chunking ────────────────────────────────────────────────────

def test_fence_aware_chunking_does_not_split_fences():
    """Regression: fence blocks must never be split across chunks."""
    from mimamsa.converters._utils import build_table_fence
    from mimamsa.converters.schema import infer_schema
    from mimamsa.chunker.recursive import RecursiveTextChunker
    from mimamsa.chunker.tiered import TieredChunker
    from mimamsa.models import HybridPage, HybridDocument, DocumentMeta
    from datetime import datetime

    headers = ["Category", "Amount", "Month", "Notes"]
    rows = [{"Category": f"cat{i}", "Amount": str(i * 100), "Month": "March", "Notes": "x"} for i in range(10)]
    schema = infer_schema(headers, rows)
    fence = build_table_fence(None, headers, rows, schema)

    prose = "Some introductory text. " * 30  # enough to trigger multiple chunks
    full_text = f"{prose}\n\n{fence}\n\nSome trailing text. " * 5

    meta = DocumentMeta(id="test-doc", source="local", path="x.txt", mime_type="text/plain",
                        modified_at=datetime(2024, 1, 1), size_bytes=0)
    pages = [HybridPage(page_number=1, content=full_text, has_tables=True)]
    hybrid = HybridDocument(meta=meta, pages=pages)

    # Use TieredChunker with low thresholds so the short test doc hits T3 (fence-aware path)
    prose_chunker = RecursiveTextChunker(chunk_size=50, chunk_overlap=10)
    tiered = TieredChunker(prose_chunker=prose_chunker, tier1_threshold=1, tier2_threshold=2)
    doc_metadata = {"id": "test-doc", "path": "x.txt", "source": "local"}
    chunks = tiered.chunk(hybrid, doc_metadata)

    # Each chunk must have balanced fence open/close counts
    for chunk in chunks:
        opens = chunk.text.count("```mimamsa-table")
        closes = chunk.text.count("\n```")
        assert opens == closes, f"Chunk {chunk.id} has unbalanced fences"

    # Exactly the chunks flagged has_tables=True must contain a fence
    for chunk in chunks:
        if chunk.metadata.get("has_tables"):
            assert "```mimamsa-table" in chunk.text
        else:
            assert "```mimamsa-table" not in chunk.text
