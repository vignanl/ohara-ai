"""Embedder prefixes and the similarity cut-off override."""
from __future__ import annotations

import pytest

from ohara.config import OharaConfig
from ohara.embedder.ollama import OllamaEmbedder
from ohara.pipeline.query import STRATEGIES
from tests.test_query import make_pipeline, make_ranked_chunk


def _sent(monkeypatch, **kwargs) -> tuple[str, str]:
    e = OllamaEmbedder(**kwargs)
    seen: list[str] = []
    monkeypatch.setattr(e, "_embed", lambda texts: seen.extend(texts) or [[0.0]] * len(texts))
    e.embed(["doc"])
    e.embed_query("q")
    return seen[0], seen[1]


def test_prefixes_are_off_by_default(monkeypatch):
    assert _sent(monkeypatch) == ("doc", "q")


@pytest.mark.parametrize("model, doc, query_start", [
    ("nomic-embed-text:latest", "search_document: doc", "search_query: "),
    ("qwen3-embedding:0.6b", "doc", "Instruct: "),
    ("embeddinggemma", "title: none | text: doc", "task: search result | query: "),
    ("some-other-model", "doc", "q"),
])
def test_prefixes_follow_the_model_family(monkeypatch, model, doc, query_start):
    sent_doc, sent_query = _sent(monkeypatch, model=model, use_prompts=True)
    assert sent_doc == doc
    assert sent_query.startswith(query_start) and sent_query.endswith("q")


def test_threshold_override():
    pipeline, retrieval, _ = make_pipeline([make_ranked_chunk(vector_score=0.1)])
    retrieval.read_units = None
    assert STRATEGIES["lookup"]["vector_threshold"] > 0.1
    assert pipeline.retrieve_context("What is my monthly premium?")[1] == []
    pipeline.vector_threshold = -1
    assert len(pipeline.retrieve_context("What is my monthly premium?")[1]) == 1


def test_config_from_env(monkeypatch):
    for var in ("OHARA_EMBEDDER_PROMPTS", "OHARA_VECTOR_THRESHOLD"):
        monkeypatch.delenv(var, raising=False)
    c = OharaConfig.from_env()
    assert c.embedder_prompts is False and c.vector_threshold is None
    monkeypatch.setenv("OHARA_EMBEDDER_PROMPTS", "true")
    monkeypatch.setenv("OHARA_VECTOR_THRESHOLD", "-1")
    c = OharaConfig.from_env()
    assert c.embedder_prompts is True and c.vector_threshold == -1.0
