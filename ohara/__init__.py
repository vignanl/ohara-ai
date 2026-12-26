from ohara.config import OharaConfig
from ohara.chunker.recursive import RecursiveTextChunker
from ohara.chunker.tiered import TieredChunker
from ohara.store.chroma import ChromaVectorStore
from ohara.reranker.cross_encoder import CrossEncoderReranker
from ohara.memory.sqlite import SQLiteConversationMemory
from ohara.prompt.builder import PromptBuilder
from ohara.pipeline.retrieve import RetrievalPipeline
from ohara.pipeline.query import QueryPipeline
from ohara.codegen.generator import TableCodeGenerator


def build_embedder(config: OharaConfig):
    if config.embedder_provider == "ollama":
        from ohara.embedder.ollama import OllamaEmbedder
        return OllamaEmbedder(
            model=config.embedder_model, base_url=config.ollama_base_url,
            use_prompts=config.embedder_prompts,
        )
    elif config.embedder_provider == "openai":
        from ohara.embedder.openai import OpenAIEmbedder
        return OpenAIEmbedder(api_key=config.openai_api_key, model=config.embedder_model)
    raise ValueError(f"Unknown embedder provider: {config.embedder_provider}")


def build_llm(config: OharaConfig):
    if config.llm_provider == "ollama":
        from ohara.llm.ollama import OllamaLLM
        return OllamaLLM(model=config.llm_model, base_url=config.ollama_base_url)
    elif config.llm_provider == "anthropic":
        from ohara.llm.anthropic import AnthropicLLM
        return AnthropicLLM(api_key=config.anthropic_api_key, model=config.llm_model)
    elif config.llm_provider == "openai":
        from ohara.llm.openai import OpenAILLM
        return OpenAILLM(
            api_key=config.openai_api_key, model=config.llm_model, base_url=config.openai_base_url
        )
    raise ValueError(f"Unknown LLM provider: {config.llm_provider}")


def build_reranker(config: OharaConfig):
    if config.reranker_model.lower() in ("none", ""):
        from ohara.reranker.passthrough import PassthroughReranker
        return PassthroughReranker()
    device = None if config.reranker_device == "auto" else config.reranker_device
    return CrossEncoderReranker(
        model=config.reranker_model, device=device,
        max_length=config.reranker_max_length or None,
    )


def _build_read_units(config: OharaConfig):
    """The read-unit store in small2big mode; None in tiered mode."""
    if config.chunking_mode == "tiered":
        return None
    if config.chunking_mode != "small2big":
        raise ValueError(f"Unknown OHARA_CHUNKING: {config.chunking_mode}")
    import os
    from ohara.store.read_units import SQLiteReadUnitStore
    os.makedirs(os.path.dirname(os.path.abspath(config.sqlite_path)), exist_ok=True)
    return SQLiteReadUnitStore(db_path=config.sqlite_path)


def build_query_pipeline(config: OharaConfig) -> QueryPipeline:
    embedder = build_embedder(config)
    store = ChromaVectorStore(persist_dir=config.chroma_persist_dir)
    reranker = build_reranker(config)
    retrieval = RetrievalPipeline(
        embedder=embedder,
        store=store,
        reranker=reranker,
        top_k_retrieve=config.top_k_retrieve,
        top_k_rerank=config.top_k_rerank,
        read_units=_build_read_units(config),
        keyword_top_k=config.keyword_top_k,
    )
    llm = build_llm(config)
    return QueryPipeline(
        retrieval=retrieval,
        memory=SQLiteConversationMemory(db_path=config.sqlite_path),
        prompt_builder=PromptBuilder(),
        llm=llm,
        code_gen=TableCodeGenerator(llm=llm),
        context_budget_tokens=config.context_budget_tokens,
        vector_threshold=config.vector_threshold,
    )


def build_ingestion_pipeline(
    config: OharaConfig,
    source=None,
    with_enrichment: bool = True,
    embedder=None,
    store=None,
    doc_index=None,
):
    """
    Build a fully-wired IngestionPipeline for the given DocumentSource.
    Pass embedder/store/doc_index to share instances with a running query pipeline.
    """
    from ohara.converters.base import ConverterRegistry
    from ohara.pipeline.ingest import IngestionPipeline
    from ohara.pipeline.enrich import default_enrichment_pipeline
    from ohara.store.sqlite_index import SQLiteDocIndex

    embedder = embedder or build_embedder(config)
    store = store or ChromaVectorStore(persist_dir=config.chroma_persist_dir)
    prose_chunker = RecursiveTextChunker(
        chunk_size=config.chunk_size, chunk_overlap=config.chunk_overlap
    )
    tiered_chunker = TieredChunker(
        prose_chunker=prose_chunker,
        tier1_threshold=config.tier1_token_threshold,
        tier2_threshold=config.tier2_token_threshold,
    )
    doc_index = doc_index or SQLiteDocIndex(db_path=config.sqlite_path)
    enrichment = default_enrichment_pipeline() if with_enrichment else None
    read_units = _build_read_units(config)
    splitter = None
    if read_units is not None:
        from ohara.chunker.small2big import SmallToBigSplitter
        splitter = SmallToBigSplitter(
            read_whole_tokens=config.read_whole_tokens,
            max_read_tokens=config.max_read_tokens,
            unit_words=config.search_unit_words,
        )

    return IngestionPipeline(
        source=source,
        converter_registry=ConverterRegistry.default(),
        tiered_chunker=tiered_chunker,
        embedder=embedder,
        store=store,
        doc_index=doc_index,
        enrichment=enrichment,
        splitter=splitter,
        read_units=read_units,
    )
