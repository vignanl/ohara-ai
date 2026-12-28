from __future__ import annotations

import time
from typing import Optional

from ohara.codegen.extractor import extract_tables
from ohara.codegen.generator import CANNOT_ANSWER, TableCodeGenerator
from ohara.codegen.sandbox import run_in_sandbox
from ohara.llm.base import LLM
from ohara.memory.base import ConversationMemory
from ohara.models import Message, QueryResult, RankedChunk
from ohara.pipeline.retrieve import RetrievalPipeline
from ohara.pipeline.router import QueryType, classify
from ohara.prompt.builder import PromptBuilder
from ohara.router.query_router import SynthesisType, classify_synthesis

# Retrieval strategy per query type (Router 1: how much to retrieve).
STRATEGIES: dict[QueryType, dict] = {
    "lookup":  {"top_k_retrieve": 20,  "top_k_rerank": 5,   "vector_threshold": 0.45},
    "summary": {"top_k_retrieve": 100, "top_k_rerank": 100,  "vector_threshold": 0.35},
}

# Search small, read whole: search units are reranked, then mapped to their read units.
# top_k_rerank here is the most read units given to the LLM; the token budget also applies.
STRATEGIES_SMALL2BIG: dict[QueryType, dict] = {
    "lookup":  {"top_k_retrieve": 30,  "top_k_rerank": 5,   "vector_threshold": 0.45},
    "summary": {"top_k_retrieve": 100, "top_k_rerank": 100, "vector_threshold": 0.35},
}


# Lookups: a document whose best page scores under this share of the top page is left out.
# At 5% no needed page was lost on 157 benchmark questions; at 10% one was.
MIN_DOCUMENT_SHARE = 0.05


def _drop_weak_documents(units: list[RankedChunk]) -> list[RankedChunk]:
    """
    Leave out documents the reranker found all but irrelevant, so that a small LLM does not
    answer from another person's tax return. A document is kept or dropped as a whole: a weak
    page of a strong document may still hold the answer.

    Only for rerankers that score from 0 to 1. A share of a raw, possibly negative, score
    means nothing, so those are left alone.
    """
    if not all(0 <= u.rerank_score <= 1 for u in units):
        return units
    best: dict[str, float] = {}
    for u in units:
        best[u.chunk.doc_id] = max(best.get(u.chunk.doc_id, 0.0), u.rerank_score)
    floor = MIN_DOCUMENT_SHARE * max(best.values(), default=0.0)
    return [u for u in units if best[u.chunk.doc_id] >= floor]


_NO_RESULT = {"", "nan", "none", "null", "[]", "{}", "series([], )"}


def _is_answer(output: str) -> bool:
    """False when the script ran but found nothing, so the text should be read instead."""
    text = output.strip().lower()
    return text not in _NO_RESULT and CANNOT_ANSWER.lower().rstrip(".") not in text


def _table_answer(
    question: str,
    table_chunks: list[RankedChunk],
    code_gen: TableCodeGenerator,
    sandbox_timeout: int,
) -> str | None:
    """
    Run LLM-generated pandas code against table chunks.
    Returns the answer on success, None on any failure or empty result (caller falls back to prose).
    """
    tables = extract_tables(table_chunks)
    if not tables:
        return None
    code = code_gen.generate(question, tables)
    result = run_in_sandbox(code, tables, timeout=sandbox_timeout)
    if result.success and _is_answer(result.output):
        sources = ", ".join(
            t.source_path.split("/")[-1] for t in tables if t.source_path
        )
        prefix = f"[Computed from: {sources}]\n\n" if sources else ""
        return prefix + result.output
    return None


class QueryPipeline:
    def __init__(
        self,
        retrieval: RetrievalPipeline,
        memory: ConversationMemory,
        prompt_builder: PromptBuilder,
        llm: LLM,
        code_gen: Optional[TableCodeGenerator] = None,
        sandbox_timeout: int = 10,
        context_budget_tokens: int = 4000,
        vector_threshold: float | None = None,
    ):
        self.retrieval = retrieval
        self.memory = memory
        self.prompt_builder = prompt_builder
        self.llm = llm
        self.code_gen = code_gen
        self.sandbox_timeout = sandbox_timeout
        self.context_budget_tokens = context_budget_tokens
        self.vector_threshold = vector_threshold

    def _threshold(self, strategy: dict) -> float:
        return strategy["vector_threshold"] if self.vector_threshold is None else self.vector_threshold

    def retrieve_context(self, question: str) -> tuple[QueryType, list[RankedChunk]]:
        """
        Router 1 + retrieval: the chunks that will be put in front of the LLM, in prompt order.
        Shared by query() and the eval harness, so evals measure exactly what users get.
        """
        query_type = classify(question)
        if query_type == "conversational":
            return query_type, []
        if getattr(self.retrieval, "read_units", None) is not None:
            return query_type, self._retrieve_small2big(question, query_type)
        strategy = STRATEGIES[query_type]
        ranked = self.retrieval.retrieve(
            question,
            top_k=strategy["top_k_rerank"],
            top_k_retrieve=strategy["top_k_retrieve"],
        )
        relevant_chunks = [c for c in ranked if c.vector_score >= self._threshold(strategy)]
        if query_type == "summary":
            relevant_chunks.sort(key=lambda c: c.chunk.metadata.get("chunk_index", 0))
        return query_type, relevant_chunks

    def _retrieve_small2big(self, question: str, query_type: QueryType) -> list[RankedChunk]:
        strategy = STRATEGIES_SMALL2BIG[query_type]
        ranked = self.retrieval.retrieve(
            question,
            top_k=strategy["top_k_retrieve"],          # rerank every search unit found
            top_k_retrieve=strategy["top_k_retrieve"],
        )
        hits = [c for c in ranked if c.vector_score >= self._threshold(strategy)]
        units = self.retrieval.expand(hits, strategy["top_k_rerank"], self.context_budget_tokens)
        if query_type == "lookup":
            units = _drop_weak_documents(units)
        if query_type == "summary":
            # Read in document order: each document's units together, in page order
            first_seen: dict[str, int] = {}
            for u in units:
                first_seen.setdefault(u.chunk.doc_id, len(first_seen))
            units.sort(key=lambda c: (first_seen[c.chunk.doc_id], c.chunk.metadata.get("chunk_index", 0)))
        return units

    def generate_answer(
        self,
        question: str,
        query_type: QueryType,
        relevant_chunks: list[RankedChunk],
        conversation_id: str = "default",
    ) -> str:
        """Router 2 + generation over an already-retrieved context. Reads history; never writes memory."""
        # Router 2: synthesis strategy
        synthesis_type: SynthesisType = classify_synthesis(question)

        answer: str | None = None

        # Aggregative path: code-gen against table chunks
        if (
            synthesis_type == "aggregative"
            and self.code_gen is not None
            and relevant_chunks
        ):
            table_chunks = [
                c for c in relevant_chunks
                if c.chunk.metadata.get("chunk_type") == "table"
                or c.chunk.metadata.get("has_tables")
            ]
            if table_chunks:
                answer = _table_answer(
                    question, table_chunks, self.code_gen, self.sandbox_timeout
                )

        # Prose path (descriptive / extractive / fallback from aggregative)
        if answer is None:
            history = self.memory.get(conversation_id)
            system_prompt = self.prompt_builder.build_system_prompt()

            if query_type == "conversational":
                # Conversational turns get the generic prompt regardless of synthesis type
                user_prompt = self.prompt_builder.build_user_prompt(
                    question, relevant_chunks, history
                )
            elif synthesis_type == "descriptive":
                user_prompt = self.prompt_builder.build_descriptive_prompt(
                    question, relevant_chunks, history
                )
            elif synthesis_type == "extractive":
                user_prompt = self.prompt_builder.build_extractive_prompt(
                    question, relevant_chunks, history
                )
            else:
                user_prompt = self.prompt_builder.build_user_prompt(
                    question, relevant_chunks, history
                )

            answer = self.llm.generate(system_prompt, user_prompt)

        return answer

    def query(self, question: str, conversation_id: str = "default") -> QueryResult:
        start = time.monotonic()

        # Router 1: retrieval strategy
        query_type, relevant_chunks = self.retrieve_context(question)

        answer = self.generate_answer(question, query_type, relevant_chunks, conversation_id)

        self.memory.add(conversation_id, Message(role="user", content=question))
        self.memory.add(conversation_id, Message(role="assistant", content=answer))

        return QueryResult(
            answer=answer,
            sources=relevant_chunks,
            conversation_id=conversation_id,
            elapsed_ms=int((time.monotonic() - start) * 1000),
        )
