from mimamsa.config import MimamsaConfig
from mimamsa.chunker.recursive import RecursiveTextChunker
from mimamsa.chunker.tiered import TieredChunker
from mimamsa.store.chroma import ChromaVectorStore
from mimamsa.reranker.cross_encoder import CrossEncoderReranker
from mimamsa.memory.sqlite import SQLiteConversationMemory
from mimamsa.prompt.builder import PromptBuilder
from mimamsa.pipeline.retrieve import RetrievalPipeline
from mimamsa.pipeline.query import QueryPipeline
from mimamsa.codegen.generator import TableCodeGenerator


def build_embedder(config: MimamsaConfig):
    if config.embedder_provider == "ollama":
        from mimamsa.embedder.ollama import OllamaEmbedder
        return OllamaEmbedder(model=config.embedder_model, base_url=config.ollama_base_url)
    elif config.embedder_provider == "openai":
        from mimamsa.embedder.openai import OpenAIEmbedder
        return OpenAIEmbedder(api_key=config.openai_api_key, model=config.embedder_model)
    raise ValueError(f"Unknown embedder provider: {config.embedder_provider}")


def build_llm(config: MimamsaConfig):
    if config.llm_provider == "ollama":
        from mimamsa.llm.ollama import OllamaLLM
        return OllamaLLM(model=config.llm_model, base_url=config.ollama_base_url)
    elif config.llm_provider == "anthropic":
        from mimamsa.llm.anthropic import AnthropicLLM
        return AnthropicLLM(api_key=config.anthropic_api_key, model=config.llm_model)
    elif config.llm_provider == "openai":
        from mimamsa.llm.openai import OpenAILLM
        return OpenAILLM(api_key=config.openai_api_key, model=config.llm_model)
    raise ValueError(f"Unknown LLM provider: {config.llm_provider}")


def build_query_pipeline(config: MimamsaConfig) -> QueryPipeline:
    embedder = build_embedder(config)
    store = ChromaVectorStore(persist_dir=config.chroma_persist_dir)
    reranker = CrossEncoderReranker()
    retrieval = RetrievalPipeline(
        embedder=embedder,
        store=store,
        reranker=reranker,
        top_k_retrieve=config.top_k_retrieve,
        top_k_rerank=config.top_k_rerank,
    )
    llm = build_llm(config)
    return QueryPipeline(
        retrieval=retrieval,
        memory=SQLiteConversationMemory(db_path=config.sqlite_path),
        prompt_builder=PromptBuilder(),
        llm=llm,
        code_gen=TableCodeGenerator(llm=llm),
    )


def build_ingestion_pipeline(
    config: MimamsaConfig,
    source,
    with_enrichment: bool = True,
):
    """Build a fully-wired IngestionPipeline for the given DocumentSource."""
    from mimamsa.converters.base import ConverterRegistry
    from mimamsa.pipeline.ingest import IngestionPipeline
    from mimamsa.pipeline.enrich import default_enrichment_pipeline
    from mimamsa.store.sqlite_index import SQLiteDocIndex

    embedder = build_embedder(config)
    store = ChromaVectorStore(persist_dir=config.chroma_persist_dir)
    prose_chunker = RecursiveTextChunker(
        chunk_size=config.chunk_size, chunk_overlap=config.chunk_overlap
    )
    tiered_chunker = TieredChunker(
        prose_chunker=prose_chunker,
        tier1_threshold=config.tier1_token_threshold,
        tier2_threshold=config.tier2_token_threshold,
    )
    doc_index = SQLiteDocIndex(db_path=config.sqlite_path)
    enrichment = default_enrichment_pipeline() if with_enrichment else None

    return IngestionPipeline(
        source=source,
        converter_registry=ConverterRegistry.default(),
        tiered_chunker=tiered_chunker,
        embedder=embedder,
        store=store,
        doc_index=doc_index,
        enrichment=enrichment,
    )
