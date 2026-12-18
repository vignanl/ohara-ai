from dataclasses import dataclass
from typing import Literal
import os

from dotenv import load_dotenv

load_dotenv()


@dataclass
class MimamsaConfig:
    llm_provider: Literal["ollama", "anthropic", "openai"] = "ollama"
    llm_model: str = "llama3.2:3b"

    embedder_provider: Literal["ollama", "openai"] = "ollama"
    embedder_model: str = "nomic-embed-text"

    ollama_base_url: str = "http://localhost:11434"

    anthropic_api_key: str = ""
    openai_api_key: str = ""

    chroma_persist_dir: str = "./data/chroma"
    sqlite_path: str = "./data/mimamsa.db"

    chunk_size: int = 512
    chunk_overlap: int = 64

    tier1_token_threshold: int = 2000   # prose tokens < this → T1 (whole-doc chunk)
    tier2_token_threshold: int = 8000   # prose tokens < this → T2 (page-level chunks)

    top_k_retrieve: int = 20
    top_k_rerank: int = 10

    server_host: str = "0.0.0.0"
    server_port: int = 8042

    @classmethod
    def from_env(cls) -> "MimamsaConfig":
        return cls(
            llm_provider=os.getenv("MIMAMSA_LLM_PROVIDER", "ollama"),
            llm_model=os.getenv("MIMAMSA_LLM_MODEL", "llama3.2:3b"),
            embedder_provider=os.getenv("MIMAMSA_EMBEDDER_PROVIDER", "ollama"),
            embedder_model=os.getenv("MIMAMSA_EMBEDDER_MODEL", "nomic-embed-text"),
            ollama_base_url=os.getenv("MIMAMSA_OLLAMA_BASE_URL", "http://localhost:11434"),
            anthropic_api_key=os.getenv("MIMAMSA_ANTHROPIC_API_KEY", ""),
            openai_api_key=os.getenv("MIMAMSA_OPENAI_API_KEY", ""),
            chroma_persist_dir=os.getenv("MIMAMSA_CHROMA_DIR", "./data/chroma"),
            sqlite_path=os.getenv("MIMAMSA_SQLITE_PATH", "./data/mimamsa.db"),
            chunk_size=int(os.getenv("MIMAMSA_CHUNK_SIZE", "512")),
            chunk_overlap=int(os.getenv("MIMAMSA_CHUNK_OVERLAP", "64")),
            tier1_token_threshold=int(os.getenv("MIMAMSA_TIER1_TOKENS", "2000")),
            tier2_token_threshold=int(os.getenv("MIMAMSA_TIER2_TOKENS", "8000")),
            top_k_retrieve=int(os.getenv("MIMAMSA_TOP_K_RETRIEVE", "20")),
            top_k_rerank=int(os.getenv("MIMAMSA_TOP_K_RERANK", "5")),
            server_host=os.getenv("MIMAMSA_SERVER_HOST", "0.0.0.0"),
            server_port=int(os.getenv("MIMAMSA_SERVER_PORT", "8042")),
        )
