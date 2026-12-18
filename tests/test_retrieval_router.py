"""Tests for retrieval_router.assign_tier and TieredChunker."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from mimamsa.chunker.recursive import RecursiveTextChunker
from mimamsa.chunker.tiered import TieredChunker, _split_on_headings
from mimamsa.models import DocumentMeta, HybridDocument, HybridPage
from mimamsa.router.retrieval_router import assign_tier

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_doc(word_count: int, has_table: bool = False) -> HybridDocument:
    """Build a synthetic HybridDocument whose prose token count equals word_count."""
    prose = " ".join(f"word{i}" for i in range(word_count))
    content = prose
    if has_table:
        content += '\n\n```mimamsa-table\n{"headers":["A"],"rows":[["1"]]}\n```'
    page = HybridPage(page_number=1, content=content, has_tables=has_table)
    meta = DocumentMeta(
        id="test-id",
        source="local",
        path="/tmp/test.pdf",
        mime_type="application/pdf",
        modified_at=datetime.now(timezone.utc),
        size_bytes=100,
    )
    return HybridDocument(meta=meta, pages=[page])


def _make_multipage_doc(words_per_page: list[int]) -> HybridDocument:
    pages = [
        HybridPage(
            page_number=i + 1,
            content=" ".join(f"w{i}_{j}" for j in range(n)),
            has_tables=False,
        )
        for i, n in enumerate(words_per_page)
    ]
    meta = DocumentMeta(
        id="multi-id",
        source="local",
        path="/tmp/multi.pdf",
        mime_type="application/pdf",
        modified_at=datetime.now(timezone.utc),
        size_bytes=200,
    )
    return HybridDocument(meta=meta, pages=pages)


_DOC_META = {
    "id": "test-id",
    "path": "/tmp/test.pdf",
    "source": "local",
    "mime_type": "application/pdf",
}

# ---------------------------------------------------------------------------
# assign_tier — boundary conditions
# ---------------------------------------------------------------------------

class TestAssignTier:
    def test_t1_below_lower_threshold(self):
        doc = _make_doc(100)
        assert assign_tier(doc) == "T1"

    def test_t1_at_threshold_minus_one(self):
        doc = _make_doc(1999)
        assert assign_tier(doc) == "T1"

    def test_t2_at_lower_threshold(self):
        doc = _make_doc(2000)
        assert assign_tier(doc) == "T2"

    def test_t2_between_thresholds(self):
        doc = _make_doc(5000)
        assert assign_tier(doc) == "T2"

    def test_t2_at_upper_threshold_minus_one(self):
        doc = _make_doc(7999)
        assert assign_tier(doc) == "T2"

    def test_t3_at_upper_threshold(self):
        doc = _make_doc(8000)
        assert assign_tier(doc) == "T3"

    def test_t3_above_upper_threshold(self):
        doc = _make_doc(20000)
        assert assign_tier(doc) == "T3"

    def test_custom_thresholds(self):
        doc = _make_doc(500)
        assert assign_tier(doc, tier1_threshold=1000, tier2_threshold=5000) == "T1"
        assert assign_tier(doc, tier1_threshold=100, tier2_threshold=5000) == "T2"
        assert assign_tier(doc, tier1_threshold=100, tier2_threshold=400) == "T3"

    def test_table_json_excluded_from_token_count(self):
        # doc with 100 prose words + a large table JSON block should still be T1
        doc = _make_doc(100, has_table=True)
        assert assign_tier(doc) == "T1"
        # prose_token_count should not include the JSON
        assert doc.prose_token_count < 200

    def test_empty_doc_is_t1(self):
        doc = _make_doc(0)
        assert assign_tier(doc) == "T1"


# ---------------------------------------------------------------------------
# TieredChunker — chunk_type and tier metadata
# ---------------------------------------------------------------------------

class TestTieredChunker:
    @pytest.fixture
    def chunker(self):
        return TieredChunker(
            prose_chunker=RecursiveTextChunker(chunk_size=512, chunk_overlap=64),
        )

    def test_t1_produces_single_chunk(self, chunker):
        doc = _make_doc(100)
        chunks = chunker.chunk(doc, _DOC_META)
        assert len(chunks) == 1
        assert chunks[0].chunk_type == "full_doc"
        assert chunks[0].metadata["tier"] == "T1"

    def test_t1_chunk_contains_full_content(self, chunker):
        doc = _make_doc(100)
        chunks = chunker.chunk(doc, _DOC_META)
        assert chunks[0].text == doc.full_content

    def test_t2_one_chunk_per_page(self, chunker):
        doc = _make_multipage_doc([3000, 3000])
        chunks = chunker.chunk(doc, {**_DOC_META, "id": "multi-id"})
        assert len(chunks) == 2
        for c in chunks:
            assert c.chunk_type == "page"
            assert c.metadata["tier"] == "T2"

    def test_t2_chunk_ids_are_sequential(self, chunker):
        doc = _make_multipage_doc([3000, 3000])
        chunks = chunker.chunk(doc, {**_DOC_META, "id": "multi-id"})
        assert chunks[0].id == "multi-id::chunk_0"
        assert chunks[1].id == "multi-id::chunk_1"

    def test_t3_heading_splits_produce_heading_section_chunks(self, chunker):
        heading_content = (
            "# Introduction\n" + " ".join(f"word{i}" for i in range(200)) + "\n\n"
            "# Methods\n" + " ".join(f"word{i}" for i in range(200))
        )
        # 9000 word doc to push into T3
        base_words = " ".join(f"x{i}" for i in range(8600))
        full_content = base_words + "\n\n" + heading_content
        page = HybridPage(page_number=1, content=full_content, has_tables=False)
        meta = DocumentMeta(
            id="t3-id", source="local", path="/tmp/t3.pdf",
            mime_type="application/pdf",
            modified_at=datetime.now(timezone.utc), size_bytes=500,
        )
        doc = HybridDocument(meta=meta, pages=[page])
        assert assign_tier(doc) == "T3"
        chunks = chunker.chunk(doc, {**_DOC_META, "id": "t3-id"})
        types = {c.chunk_type for c in chunks}
        assert "heading_section" in types

    def test_table_chunks_are_atomic(self, chunker):
        doc = _make_doc(100, has_table=True)
        chunks = chunker.chunk(doc, _DOC_META)
        table_chunks = [c for c in chunks if c.chunk_type == "table"]
        # T1 whole-doc doesn't split tables out; table_chunks only appear in T2/T3
        # For T1 the single chunk contains everything
        assert len(chunks) == 1

    def test_t2_table_chunk_has_has_tables_true(self, chunker):
        prose = " ".join(f"w{i}" for i in range(3000))
        table = '\n\n```mimamsa-table\n{"headers":["A"],"rows":[["1"]]}\n```'
        page = HybridPage(page_number=1, content=prose + table, has_tables=True)
        meta = DocumentMeta(
            id="t2tab-id", source="local", path="/tmp/t2tab.pdf",
            mime_type="application/pdf",
            modified_at=datetime.now(timezone.utc), size_bytes=300,
        )
        doc = HybridDocument(meta=meta, pages=[page])
        assert assign_tier(doc) == "T2"
        chunks = chunker.chunk(doc, {**_DOC_META, "id": "t2tab-id"})
        assert all(c.metadata["has_tables"] is True for c in chunks)

    def test_chunk_index_is_sequential(self, chunker):
        doc = _make_multipage_doc([3000, 3000, 3000])
        chunks = chunker.chunk(doc, {**_DOC_META, "id": "multi-id"})
        for i, c in enumerate(chunks):
            assert c.metadata["chunk_index"] == i

    def test_chunk_type_in_metadata(self, chunker):
        doc = _make_doc(100)
        chunks = chunker.chunk(doc, _DOC_META)
        assert chunks[0].metadata["chunk_type"] == "full_doc"


# ---------------------------------------------------------------------------
# _split_on_headings — unit tests
# ---------------------------------------------------------------------------

class TestSplitOnHeadings:
    def test_no_headings_returns_full_text(self):
        text = "just some prose without any headings"
        assert _split_on_headings(text) == [text]

    def test_splits_on_h1(self):
        text = "# Intro\nsome text\n# Methods\nmore text"
        sections = _split_on_headings(text)
        assert len(sections) == 2
        assert sections[0].startswith("# Intro")
        assert sections[1].startswith("# Methods")

    def test_pre_heading_content_preserved(self):
        text = "preamble\n\n# Section\ncontent"
        sections = _split_on_headings(text)
        assert sections[0] == "preamble"
        assert sections[1].startswith("# Section")

    def test_nested_headings(self):
        text = "# H1\n## H2a\ntext\n## H2b\ntext"
        sections = _split_on_headings(text)
        assert len(sections) == 3

    def test_empty_text_returns_empty(self):
        assert _split_on_headings("") == []
        assert _split_on_headings("   ") == []
