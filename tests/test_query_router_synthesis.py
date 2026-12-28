"""Tests for Phase 4: synthesis-type router and prompt selection."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from ohara.models import Chunk, RankedChunk
from ohara.pipeline.query import QueryPipeline, STRATEGIES
from ohara.memory.in_memory import InMemoryConversationMemory
from ohara.pipeline.retrieve import RetrievalPipeline
from ohara.prompt.builder import PromptBuilder
from ohara.router.query_router import classify_synthesis


# ---------------------------------------------------------------------------
# classify_synthesis — routing decisions
# ---------------------------------------------------------------------------

class TestClassifySynthesis:
    # aggregative
    def test_total_is_aggregative(self):
        assert classify_synthesis("what is the total income this year") == "aggregative"

    def test_how_many_is_aggregative(self):
        assert classify_synthesis("how many invoices are over 500") == "aggregative"

    def test_average_is_aggregative(self):
        assert classify_synthesis("average monthly salary last 6 months") == "aggregative"

    def test_sum_is_aggregative(self):
        assert classify_synthesis("sum of all deductions") == "aggregative"

    def test_compare_is_aggregative(self):
        assert classify_synthesis("compare january and february expenses") == "aggregative"

    # descriptive
    def test_summarize_is_descriptive(self):
        assert classify_synthesis("summarize my insurance policy") == "descriptive"

    def test_overview_is_descriptive(self):
        assert classify_synthesis("give me an overview of the contract") == "descriptive"

    def test_describe_is_descriptive(self):
        assert classify_synthesis("describe the main sections") == "descriptive"

    def test_list_all_is_descriptive(self):
        assert classify_synthesis("list all transactions from last 6 months") == "descriptive"

    def test_tell_me_about_is_descriptive(self):
        assert classify_synthesis("tell me about the refund policy") == "descriptive"

    def test_key_points_is_descriptive(self):
        assert classify_synthesis("what are the main points of this document") == "descriptive"

    def test_highlight_is_descriptive(self):
        assert classify_synthesis("highlight the key findings") == "descriptive"

    def test_analyze_is_descriptive(self):
        assert classify_synthesis("analyze the spending patterns") == "descriptive"

    # extractive
    def test_wifi_password_is_extractive(self):
        assert classify_synthesis("what is the wifi password") == "extractive"

    def test_expiry_is_extractive(self):
        assert classify_synthesis("when does the warranty expire") == "extractive"

    def test_contact_is_extractive(self):
        assert classify_synthesis("who is the emergency contact") == "extractive"

    def test_lookup_is_extractive(self):
        assert classify_synthesis("what is the monthly fee") == "extractive"

    # aggregative takes priority over descriptive signals
    def test_aggregative_beats_descriptive_keywords(self):
        # "breakdown" looks descriptive but total/compare signals make it aggregative
        assert classify_synthesis("total breakdown of all invoices") == "aggregative"


# ---------------------------------------------------------------------------
# PromptBuilder — prompt templates
# ---------------------------------------------------------------------------

class TestPromptBuilder:
    def _chunks(self, text="relevant context"):
        chunk = Chunk(id="c1", doc_id="d1", text=text,
                      metadata={"source_path": "/docs/file.pdf"})
        return [RankedChunk(chunk=chunk, vector_score=0.9, rerank_score=0.85)]

    def test_extractive_prompt_asks_for_exact_answer(self):
        pb = PromptBuilder()
        prompt = pb.build_extractive_prompt("what is the fee?", self._chunks(), [])
        assert "exact answer" in prompt.lower() or "extract" in prompt.lower()
        assert "what is the fee?" in prompt

    def test_extractive_prompt_includes_context(self):
        pb = PromptBuilder()
        prompt = pb.build_extractive_prompt("question", self._chunks("my context text"), [])
        assert "my context text" in prompt

    def test_descriptive_prompt_asks_for_synthesis(self):
        pb = PromptBuilder()
        prompt = pb.build_descriptive_prompt("summarize this", self._chunks(), [])
        assert "synthesize" in prompt.lower() or "comprehensive" in prompt.lower()

    def test_descriptive_prompt_includes_context(self):
        pb = PromptBuilder()
        prompt = pb.build_descriptive_prompt("request", self._chunks("doc content"), [])
        assert "doc content" in prompt

    def test_extractive_no_chunks_returns_raw_query(self):
        pb = PromptBuilder()
        prompt = pb.build_extractive_prompt("hello", [], [])
        assert "hello" in prompt

    def test_descriptive_no_chunks_returns_raw_query(self):
        pb = PromptBuilder()
        prompt = pb.build_descriptive_prompt("hello", [], [])
        assert "hello" in prompt


# ---------------------------------------------------------------------------
# QueryPipeline — prompt dispatch by synthesis type
# ---------------------------------------------------------------------------

def _make_chunk(text="text", vector_score=0.9):
    chunk = Chunk(id="c1", doc_id="d1", text=text,
                  metadata={"source_path": "/f.pdf", "chunk_index": 0, "source": "local"})
    return RankedChunk(chunk=chunk, vector_score=vector_score, rerank_score=0.8)


def _make_pipeline(chunks=None):
    retrieval = MagicMock(spec=RetrievalPipeline)
    retrieval.retrieve.return_value = chunks or []
    llm = MagicMock()
    llm.generate.return_value = "answer"
    pb = MagicMock(spec=PromptBuilder)
    pb.build_system_prompt.return_value = "system"
    pb.build_extractive_prompt.return_value = "extractive_prompt"
    pb.build_descriptive_prompt.return_value = "descriptive_prompt"
    pb.build_user_prompt.return_value = "generic_prompt"
    pipeline = QueryPipeline(
        retrieval=retrieval,
        memory=InMemoryConversationMemory(),
        prompt_builder=pb,
        llm=llm,
    )
    return pipeline, llm, pb


class TestQueryPipelineSynthesisDispatch:
    def test_extractive_query_uses_extractive_prompt(self):
        pipeline, llm, pb = _make_pipeline([_make_chunk()])
        pipeline.query("what is the wifi password", "conv")
        pb.build_extractive_prompt.assert_called_once()
        pb.build_descriptive_prompt.assert_not_called()

    def test_descriptive_query_uses_descriptive_prompt(self):
        pipeline, llm, pb = _make_pipeline([_make_chunk()])
        pipeline.query("summarize my insurance policy", "conv")
        pb.build_descriptive_prompt.assert_called_once()
        pb.build_extractive_prompt.assert_not_called()

    def test_conversational_uses_generic_prompt(self):
        pipeline, llm, pb = _make_pipeline()
        pipeline.query("hello", "conv")
        pb.build_user_prompt.assert_called_once()

    def test_aggregative_with_no_code_gen_falls_back_to_prose(self):
        pipeline, llm, pb = _make_pipeline([_make_chunk()])
        # No code_gen wired — aggregative query falls back to prose
        pipeline.query("what is the total salary", "conv")
        # LLM is still called for prose fallback
        llm.generate.assert_called_once()


@pytest.mark.parametrize("output,read_text_instead", [
    ("Cannot answer from available data.", True), ("Cannot answer from available data", True),
    ("nan", True), ("", True), ("None", True), ("Total: 71,000", False), ("0", False)])
def test_empty_calculation_falls_back_to_reading(output, read_text_instead):
    from ohara.codegen.generator import TableCodeGenerator
    table = '```ohara-table\n{"headers": ["a"], "rows": [{"a": 1}], "schema": {}}\n```'
    chunk = _make_chunk(table)
    chunk.chunk.metadata["chunk_type"] = "table"
    pipeline, llm, _ = _make_pipeline()
    writer = MagicMock()
    writer.generate.return_value = f"print({output!r})"
    pipeline.code_gen = TableCodeGenerator(llm=writer)
    answer = pipeline.generate_answer("sum of all payments", "lookup", [chunk])
    assert (answer == "answer") is read_text_instead
    assert llm.generate.called is read_text_instead


@pytest.mark.parametrize("build", ["build_user_prompt", "build_extractive_prompt", "build_descriptive_prompt"])
def test_prompts_name_the_file_but_not_its_folders(build):
    chunk = _make_chunk("text")
    chunk.chunk.metadata["source_path"] = "/Users/someone/Private Folder/bill.pdf"
    prompt = getattr(PromptBuilder(), build)("what is the fee?", [chunk], [])
    assert "[Source: bill.pdf]" in prompt and "someone" not in prompt and "Private Folder" not in prompt
