from unittest.mock import MagicMock
from mimamsa.pipeline.query import QueryPipeline, STRATEGIES
from mimamsa.pipeline.retrieve import RetrievalPipeline
from mimamsa.memory.in_memory import InMemoryConversationMemory
from mimamsa.prompt.builder import PromptBuilder
from mimamsa.models import RankedChunk, Chunk


def make_ranked_chunk(
    text="sample text",
    doc_id="doc1",
    path="/doc.txt",
    vector_score=0.9,
    rerank_score=0.85,
    chunk_index=0,
):
    chunk = Chunk(
        id=f"{doc_id}::chunk_{chunk_index}",
        doc_id=doc_id,
        text=text,
        metadata={"source_path": path, "chunk_index": chunk_index, "source": "local"},
    )
    return RankedChunk(chunk=chunk, vector_score=vector_score, rerank_score=rerank_score)


def make_pipeline(chunks=None):
    retrieval = MagicMock(spec=RetrievalPipeline)
    retrieval.retrieve.return_value = chunks or []
    llm = MagicMock()
    llm.generate.return_value = "Generated answer."
    pipeline = QueryPipeline(
        retrieval=retrieval,
        memory=InMemoryConversationMemory(),
        prompt_builder=PromptBuilder(),
        llm=llm,
    )
    return pipeline, retrieval, llm


# --- existing tests ---

def test_query_pipeline_returns_result():
    pipeline, _, _ = make_pipeline([make_ranked_chunk()])
    result = pipeline.query("What is the answer?", conversation_id="test-conv")
    assert result.answer == "Generated answer."
    assert result.conversation_id == "test-conv"
    assert result.elapsed_ms >= 0
    assert len(result.sources) == 1


def test_memory_is_updated():
    pipeline, _, _ = make_pipeline()
    pipeline.query("First question", "conv1")
    pipeline.query("Second question", "conv1")
    history = pipeline.memory.get("conv1")
    assert len(history) == 4  # 2 user + 2 assistant
    assert history[0].role == "user"
    assert history[1].role == "assistant"


def test_prompt_builder_system():
    builder = PromptBuilder()
    prompt = builder.build_system_prompt()
    assert "Mimamsa" in prompt
    assert "context" in prompt.lower()


def test_prompt_builder_user():
    builder = PromptBuilder()
    chunks = [make_ranked_chunk("Relevant text here")]
    prompt = builder.build_user_prompt("My question", chunks, [])
    assert "My question" in prompt
    assert "Relevant text here" in prompt


# --- routing behaviour ---

def test_conversational_skips_retrieval():
    pipeline, retrieval, _ = make_pipeline()
    result = pipeline.query("hello", "conv1")
    retrieval.retrieve.assert_not_called()
    assert result.sources == []


def test_lookup_uses_correct_strategy():
    pipeline, retrieval, _ = make_pipeline([make_ranked_chunk()])
    pipeline.query("what is the wifi password?", "conv1")
    retrieval.retrieve.assert_called_once_with(
        "what is the wifi password?",
        top_k=STRATEGIES["lookup"]["top_k_rerank"],
        top_k_retrieve=STRATEGIES["lookup"]["top_k_retrieve"],
    )


def test_summary_uses_correct_strategy():
    pipeline, retrieval, _ = make_pipeline([make_ranked_chunk()])
    pipeline.query("summarize my insurance policy", "conv1")
    retrieval.retrieve.assert_called_once_with(
        "summarize my insurance policy",
        top_k=STRATEGIES["summary"]["top_k_rerank"],
        top_k_retrieve=STRATEGIES["summary"]["top_k_retrieve"],
    )


def test_chunks_below_threshold_excluded():
    high = make_ranked_chunk(text="Good match", vector_score=0.9)
    low = make_ranked_chunk(text="Poor match", vector_score=0.2, chunk_index=1)
    pipeline, _, _ = make_pipeline([high, low])
    result = pipeline.query("what is the monthly fee?", "conv1")
    assert len(result.sources) == 1
    assert result.sources[0].vector_score == 0.9


def test_summary_chunks_sorted_by_chunk_index():
    late = make_ranked_chunk(text="Last section", vector_score=0.8, chunk_index=5)
    early = make_ranked_chunk(text="First section", vector_score=0.7, chunk_index=0)
    pipeline, _, _ = make_pipeline([late, early])
    result = pipeline.query("summarize this document", "conv1")
    assert result.sources[0].chunk.metadata["chunk_index"] == 0
    assert result.sources[1].chunk.metadata["chunk_index"] == 5


def test_prompt_builder_no_chunks():
    builder = PromptBuilder()
    prompt = builder.build_user_prompt("Just chatting", [], [])
    assert "Just chatting" in prompt
    assert "CONTEXT" not in prompt
