from dataclasses import dataclass, field
from typing import Literal
import os

from dotenv import load_dotenv

load_dotenv()

# File types Ohara can convert (see ohara/converters)
SUPPORTED_EXTENSIONS = [
    ".txt", ".md", ".pdf", ".docx", ".xlsx", ".csv", ".pptx", ".epub", ".html", ".htm",
]


def _split_dirs(value: str) -> list[str]:
    return [d.strip() for d in value.split(",") if d.strip()]


@dataclass
class OharaConfig:
    llm_provider: Literal["ollama", "anthropic", "openai"] = "ollama"
    llm_model: str = "llama3.2:3b"

    embedder_provider: Literal["ollama", "openai"] = "ollama"
    embedder_model: str = "nomic-embed-text"
    # Add the query/document prefixes the model was trained with (ohara/embedder/ollama.py).
    # Changing it, or the model, needs a re-index.
    embedder_prompts: bool = False
    # Lowest cosine similarity a search hit may have; None = per-query-type defaults, which
    # were set for nomic-embed-text without prefixes. -1 turns the cut-off off.
    vector_threshold: float | None = None

    ollama_base_url: str = "http://localhost:11434"

    anthropic_api_key: str = ""
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"

    chroma_persist_dir: str = "./data/chroma"
    sqlite_path: str = "./data/ohara.db"

    chunk_size: int = 512
    chunk_overlap: int = 64

    tier1_token_threshold: int = 2000   # prose tokens < this → T1 (whole-doc chunk)
    tier2_token_threshold: int = 8000   # prose tokens < this → T2 (page-level chunks)

    # How documents are split. "small2big" (default): search small units, read their
    # parent (docs/DESIGN.md, section 5). "tiered": the chunk that is searched is the chunk
    # the LLM reads (T1/T2/T3 above). Changing it needs a re-index.
    chunking_mode: Literal["tiered", "small2big"] = "small2big"
    read_whole_tokens: int = 3000       # small2big: documents up to this are read whole
    max_read_tokens: int = 2000         # small2big: longest page or section read as one unit
    search_unit_words: int = 120        # small2big: size of a search unit
    context_budget_tokens: int = 4000   # small2big: most tokens of document text per answer
    keyword_top_k: int = 10             # small2big: BM25 keyword hits added to the vector hits, 0 = off

    reranker_device: str = "cpu"        # cpu | mps | cuda | auto
    reranker_model: str = "BAAI/bge-reranker-base"   # HF cross-encoder id, or "none"
    reranker_max_length: int = 0        # tokens per (query, chunk) pair; 0 = model default

    top_k_retrieve: int = 20
    top_k_rerank: int = 10

    server_host: str = "0.0.0.0"
    server_port: int = 8042

    # Folder sync: folders Ohara keeps indexed, and seconds between passes (0 = startup only)
    docs_dirs: list[str] = field(default_factory=list)
    sync_interval_seconds: int = 300

    @classmethod
    def from_env(cls) -> "OharaConfig":
        return cls(
            llm_provider=os.getenv("OHARA_LLM_PROVIDER", "ollama"),
            llm_model=os.getenv("OHARA_LLM_MODEL", "llama3.2:3b"),
            embedder_provider=os.getenv("OHARA_EMBEDDER_PROVIDER", "ollama"),
            embedder_model=os.getenv("OHARA_EMBEDDER_MODEL", "nomic-embed-text"),
            embedder_prompts=os.getenv("OHARA_EMBEDDER_PROMPTS", "false").lower() in ("1", "true", "yes"),
            vector_threshold=(
                float(os.environ["OHARA_VECTOR_THRESHOLD"]) if os.getenv("OHARA_VECTOR_THRESHOLD") else None
            ),
            ollama_base_url=os.getenv("OHARA_OLLAMA_BASE_URL", "http://localhost:11434"),
            anthropic_api_key=os.getenv("OHARA_ANTHROPIC_API_KEY", ""),
            openai_api_key=os.getenv("OHARA_OPENAI_API_KEY", ""),
            openai_base_url=os.getenv("OHARA_OPENAI_BASE_URL", "https://api.openai.com/v1"),
            chroma_persist_dir=os.getenv("OHARA_CHROMA_DIR", "./data/chroma"),
            sqlite_path=os.getenv("OHARA_SQLITE_PATH", "./data/ohara.db"),
            chunk_size=int(os.getenv("OHARA_CHUNK_SIZE", "512")),
            chunk_overlap=int(os.getenv("OHARA_CHUNK_OVERLAP", "64")),
            tier1_token_threshold=int(os.getenv("OHARA_TIER1_TOKENS", "2000")),
            tier2_token_threshold=int(os.getenv("OHARA_TIER2_TOKENS", "8000")),
            chunking_mode=os.getenv("OHARA_CHUNKING", "small2big"),
            read_whole_tokens=int(os.getenv("OHARA_READ_WHOLE_TOKENS", "3000")),
            max_read_tokens=int(os.getenv("OHARA_MAX_READ_TOKENS", "2000")),
            search_unit_words=int(os.getenv("OHARA_SEARCH_UNIT_WORDS", "120")),
            context_budget_tokens=int(os.getenv("OHARA_CONTEXT_BUDGET", "4000")),
            keyword_top_k=int(os.getenv("OHARA_KEYWORD_TOP_K", "10")),
            reranker_device=os.getenv("OHARA_RERANKER_DEVICE", "cpu"),
            reranker_model=os.getenv("OHARA_RERANKER_MODEL", "BAAI/bge-reranker-base"),
            reranker_max_length=int(os.getenv("OHARA_RERANKER_MAX_LENGTH", "0")),
            top_k_retrieve=int(os.getenv("OHARA_TOP_K_RETRIEVE", "20")),
            top_k_rerank=int(os.getenv("OHARA_TOP_K_RERANK", "5")),
            server_host=os.getenv("OHARA_SERVER_HOST", "0.0.0.0"),
            server_port=int(os.getenv("OHARA_SERVER_PORT", "8042")),
            docs_dirs=_split_dirs(os.getenv("OHARA_DOCS_DIRS", "")),
            sync_interval_seconds=int(os.getenv("OHARA_SYNC_INTERVAL", "300")),
        )
