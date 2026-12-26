"""Keyword (BM25) search next to vector search: the index, the merge, and staying in sync."""
from __future__ import annotations

import pytest

from ohara.config import SUPPORTED_EXTENSIONS
from ohara.models import Chunk
from ohara.pipeline.retrieve import RetrievalPipeline
from ohara.reranker.passthrough import PassthroughReranker
from ohara.store.chroma import ChromaVectorStore
from ohara.store.read_units import SQLiteReadUnitStore, keyword_query
from ohara.sync import FolderSync
from tests.test_small2big import _pipeline


def _unit(id_, text, doc="d1"):
    return Chunk(id=id_, doc_id=doc, text=text, metadata={"parent_id": f"{doc}::p"})


@pytest.fixture
def units(tmp_path):
    store = SQLiteReadUnitStore(str(tmp_path / "o.db"))
    store.replace("d1", [], [_unit("a", "Adjust the sharpness of the picture"),
                             _unit("b", "Connect the TV to the network"),
                             _unit("c", "Policy number P/211221/01/2024/001847")])
    return store


def test_query_drops_question_words_and_cannot_break_fts_syntax(units):
    assert keyword_query("What is my policy number?") == '"policy" OR "number"'
    assert keyword_query("what is it?") == ""
    assert units.keyword_search("what is it?", 5) == []
    for nasty in ('"unbalanced', "a AND (b", "NEAR(x", "col:val*", "-", "NOT OR AND"):
        units.keyword_search(nasty, 5)


def test_finds_exact_terms_word_forms_and_ids(units):
    assert units.keyword_search("Sharpness", 5) == ["a"]
    assert units.keyword_search("connecting to networks", 5) == ["b"]
    assert units.keyword_search("Which policy is 001847?", 5) == ["c"]
    assert units.keyword_search("Sharpness", 0) == []


def test_replace_and_delete_keep_the_index_current(units):
    units.replace("d1", [], [_unit("a2", "Brightness")])
    assert units.keyword_search("sharpness brightness", 5) == ["a2"]
    units.replace("d2", [], [_unit("z", "Brightness", doc="d2")])
    units.delete("d1")
    assert units.keyword_search("brightness", 5) == ["z"]


class _Embedder:
    def embed_query(self, q):
        return [1.0, 0.0]


def test_candidates_add_missed_keyword_hits_with_their_real_vector_score(tmp_path, units):
    chroma = ChromaVectorStore(str(tmp_path / "chroma"))
    chroma.upsert([_unit("a", "sharpness"), _unit("b", "network"), _unit("c", "policy")],
                  [[0.6, 0.8], [2.0, 0.0], [0.8, 0.6]])

    def ids(keyword_top_k, question, top_k=1):
        rp = RetrievalPipeline(_Embedder(), chroma, PassthroughReranker(),
                               read_units=units, keyword_top_k=keyword_top_k)
        return [(h.chunk.id, round(h.score, 3)) for h in rp.candidates(question, top_k)]

    assert ids(0, "sharpness") == [("b", 1.0)]                    # off: vectors only
    assert ids(5, "sharpness") == [("b", 1.0), ("a", 0.6)]        # added, cosine score
    assert ids(5, "network") == [("b", 1.0)]                      # found by both: once
    assert ids(5, "sharpness", top_k=3) == [("b", 1.0), ("c", 0.8), ("a", 0.6)]
    assert chroma.get_scored(["gone", "a"], [1.0, 0.0])[0].chunk.id == "a"
    assert chroma.get_scored([], [1.0, 0.0]) == []


def test_sync_adds_and_removes_keyword_entries(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "note.txt").write_text("The spare key is kept under the bougainvillea pot.")
    pipeline, store, read_units = _pipeline(tmp_path)
    sync = FolderSync([str(docs)], SUPPORTED_EXTENSIONS, pipeline)
    sync.sync()
    hits = read_units.keyword_search("bougainvillea", 5)
    assert hits and set(hits) <= set(store.chunks)
    (docs / "note.txt").unlink()
    sync.sync()
    assert read_units.keyword_search("bougainvillea", 5) == []
