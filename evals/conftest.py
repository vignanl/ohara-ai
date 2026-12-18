"""
Session-scoped fixture: indexes evals/fixtures/ into a temp ChromaDB collection,
returns a ready QueryPipeline. All eval tests share this single indexed session.

Run with:
    pytest evals/ -v -m integration

Requires Ollama running at http://localhost:11434 with:
    ollama pull nomic-embed-text
    ollama pull llama3.2:3b
"""
import os
import pytest
from pathlib import Path


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "integration: end-to-end tests requiring Ollama and ChromaDB (run with -m integration)",
    )


def _ollama_available(base_url: str) -> bool:
    import httpx
    try:
        httpx.get(f"{base_url}/api/tags", timeout=3).raise_for_status()
        return True
    except Exception:
        return False


@pytest.fixture(scope="session")
def eval_pipeline(tmp_path_factory):
    base_url = os.getenv("OHARA_OLLAMA_BASE_URL", "http://localhost:11434")
    if not _ollama_available(base_url):
        pytest.skip("Ollama not reachable — skipping integration evals")

    chroma_dir = str(tmp_path_factory.mktemp("eval_chroma"))

    from ohara.config import OharaConfig
    from ohara.embedder.ollama import OllamaEmbedder
    from ohara.llm.ollama import OllamaLLM
    from ohara.store.chroma import ChromaVectorStore
    from ohara.reranker.cross_encoder import CrossEncoderReranker
    from ohara.memory.in_memory import InMemoryConversationMemory
    from ohara.prompt.builder import PromptBuilder
    from ohara.pipeline.retrieve import RetrievalPipeline
    from ohara.pipeline.query import QueryPipeline
    from ohara.pipeline.ingest import IngestionPipeline
    from ohara.sources.local import LocalFileSystemSource
    from ohara.converters.base import ConverterRegistry
    from ohara.chunker.recursive import RecursiveTextChunker
    from ohara.chunker.tiered import TieredChunker

    config = OharaConfig.from_env()
    embedder = OllamaEmbedder(model=config.embedder_model, base_url=base_url)
    store = ChromaVectorStore(persist_dir=chroma_dir, collection_name="eval_test")
    reranker = CrossEncoderReranker()

    fixture_dir = Path(__file__).parent / "fixtures"
    source = LocalFileSystemSource(str(fixture_dir), [".txt"])
    prose_chunker = RecursiveTextChunker(chunk_size=config.chunk_size, chunk_overlap=config.chunk_overlap)
    IngestionPipeline(
        source=source,
        converter_registry=ConverterRegistry.default(),
        tiered_chunker=TieredChunker(prose_chunker=prose_chunker),
        embedder=embedder,
        store=store,
    ).run(force_reindex=True)

    pipeline = QueryPipeline(
        retrieval=RetrievalPipeline(embedder=embedder, store=store, reranker=reranker),
        memory=InMemoryConversationMemory(),
        prompt_builder=PromptBuilder(),
        llm=OllamaLLM(model=config.llm_model, base_url=base_url),
    )
    return pipeline
