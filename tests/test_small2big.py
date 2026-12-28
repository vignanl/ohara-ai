"""Search small, read whole: splitting, the read-unit store, expansion, ingest and sync."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from ohara.chunker.recursive import RecursiveTextChunker
from ohara.chunker.small2big import SmallToBigSplitter, estimate_tokens
from ohara.chunker.tiered import TieredChunker
from ohara.config import SUPPORTED_EXTENSIONS
from ohara.converters._utils import build_table_fence
from ohara.converters.base import ConverterRegistry
from ohara.models import Chunk, DocumentMeta, HybridDocument, HybridPage, RankedChunk
from ohara.pipeline.ingest import IngestionPipeline
from ohara.pipeline.query import QueryPipeline, _drop_weak_documents
from ohara.pipeline.retrieve import RetrievalPipeline
from ohara.store.read_units import SQLiteReadUnitStore
from ohara.store.sqlite_index import SQLiteDocIndex
from ohara.sync import FolderSync
from tests.test_sync import FakeEmbedder, MemoryStore


def _doc(pages: list[str], sheets: list[str | None] | None = None) -> HybridDocument:
    meta = DocumentMeta(id="d1", source="local", path="/docs/statement.xlsx", mime_type="x",
                        modified_at=datetime.now(timezone.utc), size_bytes=1)
    sheets = sheets or [None] * len(pages)
    return HybridDocument(meta=meta, pages=[
        HybridPage(page_number=i + 1, content=t, has_tables="```ohara-table" in t, sheet_name=s)
        for i, (t, s) in enumerate(zip(pages, sheets))
    ])


META = {"id": "d1", "path": "/docs/statement.xlsx", "source": "local"}


def _table(n_rows: int) -> str:
    rows = [{"Date": f"2024-03-{i + 1:02d}", "Description": f"UPI payment {i}", "Debit": 100 + i}
            for i in range(n_rows)]
    return build_table_fence("Transactions", ["Date", "Description", "Debit"], rows,
                             {"Date": "date", "Description": "str", "Debit": "number"})


def test_small_document_is_one_read_unit_with_many_search_units():
    prose = " ".join(f"word{i}" for i in range(500))
    reads, searches = SmallToBigSplitter(unit_words=100).split(_doc([prose, prose]), META)
    assert len(reads) == 1 and reads[0].chunk_type == "full_doc"
    assert len(searches) >= 8
    assert all(s.metadata["parent_id"] == reads[0].id for s in searches)
    assert searches[0].text.startswith("Document: statement.xlsx | Page 1\n")


def test_table_rows_are_searchable_text_and_tables_stay_whole_in_read_units():
    doc = _doc(["Account summary", _table(60)], sheets=["Summary", "Transactions"])
    splitter = SmallToBigSplitter(read_whole_tokens=100, max_read_tokens=100_000, unit_words=50)
    reads, searches = splitter.split(doc, META)
    assert [r.chunk_type for r in reads] == ["page", "page"]          # too big to read whole
    assert reads[1].text.count("```ohara-table") == 1 and reads[1].metadata["has_tables"]
    rows = [s for s in searches if s.chunk_type == "table_rows"]
    assert len(rows) > 1
    assert "Description: UPI payment 7" in "".join(s.text for s in rows)
    assert all("```" not in s.text for s in searches)                  # no JSON in search units
    assert rows[0].text.startswith("Document: statement.xlsx | Sheet: Transactions\nTable (Transactions)")


def test_long_page_is_split_into_sections_under_the_limit():
    page = "\n\n".join(f"# Section {i}\n" + " ".join(["clause"] * 300) for i in range(6))
    splitter = SmallToBigSplitter(read_whole_tokens=10, max_read_tokens=1500)
    reads, _ = splitter.split(_doc([page]), META)
    assert len(reads) > 1
    assert all(r.chunk_type == "section" for r in reads)
    assert all(estimate_tokens(r.text) <= 1500 for r in reads)


def test_read_unit_store_roundtrip_and_delete(tmp_path):
    store = SQLiteReadUnitStore(str(tmp_path / "o.db"))
    reads, _ = SmallToBigSplitter().split(_doc(["hello world"]), META)
    store.replace("d1", reads)
    got = store.get_many([reads[0].id, "missing"])
    assert list(got) == [reads[0].id] and got[reads[0].id].text == "hello world"
    assert "source_path" not in got[reads[0].id].metadata   # taken from the search unit
    store.delete("d1")
    assert store.get_many([reads[0].id]) == {} and store.list_doc_ids() == set()


def _hit(id_, parent, score, path="/a.pdf", doc="a"):
    meta = {"source_path": path}
    if parent:
        meta["parent_id"] = parent
    return RankedChunk(chunk=Chunk(id=id_, doc_id=doc, text="x", metadata=meta),
                       vector_score=0.9, rerank_score=score)


def test_expand_dedupes_parents_keeps_rank_order_and_respects_budget(tmp_path):
    store = SQLiteReadUnitStore(str(tmp_path / "o.db"))
    big, small, other = "B" * 3000, "s" * 300, "o" * 300     # 1000, 100, 100 est. tokens
    store.replace("a", [Chunk(id="p_big", doc_id="a", text=big, metadata={"chunk_index": 0}),
                        Chunk(id="p_small", doc_id="a", text=small, metadata={"chunk_index": 1})])
    store.replace("b", [Chunk(id="p_other", doc_id="b", text=other, metadata={"chunk_index": 0})])
    rp = RetrievalPipeline(embedder=None, store=None, reranker=None, read_units=store)
    hits = [_hit("s1", "p_small", 0.9), _hit("s2", "p_small", 0.8), _hit("s3", "p_big", 0.7),
            _hit("s4", "p_other", 0.6, path="/b.pdf", doc="b"), _hit("s5", "p_gone", 0.5)]

    out = rp.expand(hits, max_units=5, budget_tokens=500)
    assert [c.chunk.id for c in out] == ["p_small", "p_other"]   # big skipped, gone dropped
    assert out[0].rerank_score == 0.9 and out[0].chunk.metadata["source_path"] == "/a.pdf"

    out = rp.expand(hits, max_units=1, budget_tokens=10)          # first unit always kept
    assert [c.chunk.id for c in out] == ["p_small"]

    tiered = _hit("t1", None, 0.95)                               # tiered-mode chunk as is
    assert rp.expand([tiered], 5, 500)[0].chunk.id == "t1"


def _pipeline(tmp_path):
    store, index = MemoryStore(), SQLiteDocIndex(str(tmp_path / "ohara.db"))
    read_units = SQLiteReadUnitStore(str(tmp_path / "ohara.db"))
    pipeline = IngestionPipeline(
        source=None,
        converter_registry=ConverterRegistry.default(),
        tiered_chunker=TieredChunker(prose_chunker=RecursiveTextChunker()),
        embedder=FakeEmbedder(), store=store, doc_index=index,
        splitter=SmallToBigSplitter(unit_words=20), read_units=read_units,
    )
    return pipeline, store, read_units


def test_ingest_and_sync_keep_both_stores_in_step(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "note.txt").write_text(" ".join(f"w{i}" for i in range(200)))
    pipeline, store, read_units = _pipeline(tmp_path)
    sync = FolderSync([str(docs)], SUPPORTED_EXTENSIONS, pipeline)

    assert sync.sync().added == 1
    assert len(store.chunks) > 1
    parents = {c.metadata["parent_id"] for c in store.chunks.values()}
    assert len(parents) == 1 and len(read_units.get_many(list(parents))) == 1

    (docs / "note.txt").unlink()
    assert sync.sync().removed == 1
    assert store.chunks == {} and read_units.list_doc_ids() == set()


def _ranked(*docs_and_scores):
    return [_hit(f"u{i}", None, score, doc=doc) for i, (doc, score) in enumerate(docs_and_scores)]


def _docs(units):
    return [u.chunk.doc_id for u in units]


def test_documents_far_below_the_best_one_are_left_out():
    # "What is the total tax liability for Arjun?": the others' returns scored under 1%
    units = _ranked(("arjun", 0.775), ("nandita", 0.007), ("priya", 0.004))
    assert _docs(_drop_weak_documents(units)) == ["arjun"]
    assert _drop_weak_documents([]) == []


def test_a_weak_page_of_a_strong_document_is_kept():
    units = _ranked(("policy", 0.9), ("bill", 0.02), ("policy", 0.001))
    assert _docs(_drop_weak_documents(units)) == ["policy", "policy"]


def test_a_comparison_keeps_both_documents():
    # Measured for "Compare the premiums of Suresh and Kavitha"
    units = _ranked(("suresh", 0.091), ("kavitha", 0.006))
    assert _docs(_drop_weak_documents(units)) == ["suresh", "kavitha"]


def test_raw_reranker_scores_are_left_alone():
    for scores in ((8.1, 0.2), (-1.0, -9.0), (0.5, -3.0)):
        units = _ranked(("a", scores[0]), ("b", scores[1]))
        assert _drop_weak_documents(units) == units


@pytest.mark.parametrize("query_type, kept", [("lookup", ["a"]), ("summary", ["a", "b"])])
def test_only_lookups_leave_documents_out(query_type, kept):
    units = _ranked(("a", 0.9), ("b", 0.001))

    class Retrieval:
        read_units = object()
        def retrieve(self, *args, **kwargs): return units
        def expand(self, hits, *args): return list(hits)

    pipeline = QueryPipeline(retrieval=Retrieval(), memory=None, prompt_builder=None, llm=None)
    assert _docs(pipeline._retrieve_small2big("q", query_type)) == kept
