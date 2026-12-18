from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, List, Tuple

_FENCE_PATTERN = re.compile(r"```mimamsa-table\n.*?\n```", re.DOTALL)


@dataclass
class DocumentMeta:
    id: str                    # sha256(file_content) — stable across renames
    source: str                # "local"
    path: str
    mime_type: str
    modified_at: datetime
    size_bytes: int
    metadata: dict = field(default_factory=dict)


@dataclass
class RawDocument:
    meta: DocumentMeta
    content: bytes


@dataclass
class HybridPage:
    """One logical unit of a converted document: a PDF page, XLSX sheet, PPTX slide, etc."""
    page_number: int
    content: str        # Hybrid Markdown with embedded ```mimamsa-table fences
    has_tables: bool
    sheet_name: str | None = None   # XLSX sheet name; None for all other formats


@dataclass
class HybridDocument:
    """
    Canonical intermediate format produced by all converters.
    Stores page-level structure needed by the Phase 2 TieredChunker.
    """
    meta: DocumentMeta
    pages: list[HybridPage]

    @property
    def full_content(self) -> str:
        return "\n\n---\n\n".join(p.content for p in self.pages)

    @property
    def has_tables(self) -> bool:
        return any(p.has_tables for p in self.pages)

    @property
    def prose_token_count(self) -> int:
        """Word count of prose only (mimamsa-table JSON excluded). Used by Phase 2 tier assignment."""
        text = _FENCE_PATTERN.sub("", self.full_content)
        return len(text.split())


@dataclass
class Chunk:
    id: str                    # "{doc_id}::chunk_{index}"
    doc_id: str
    text: str
    metadata: dict
    chunk_type: str = "prose"  # "full_doc" | "page" | "heading_section" | "table" | "prose"


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float               # Cosine similarity score


@dataclass
class RankedChunk:
    chunk: Chunk
    vector_score: float
    rerank_score: float


@dataclass
class Message:
    role: str                  # "user" or "assistant"
    content: str
    timestamp: datetime = field(default_factory=datetime.utcnow)


@dataclass
class QueryResult:
    answer: str
    sources: List[RankedChunk]
    conversation_id: str
    elapsed_ms: int


@dataclass
class TableData:
    """Parsed content of a single mimamsa-table fence block."""
    sheet: str | None
    headers: list[str]
    rows: list[dict[str, Any]]
    schema: dict[str, str]
    source_path: str
    chunk_id: str


@dataclass
class SandboxResult:
    success: bool
    output: str = ""    # stdout on success
    error: str = ""     # stderr / timeout message on failure


@dataclass
class IngestionStats:
    indexed: int = 0
    skipped: int = 0
    errors: List[Tuple[str, str]] = field(default_factory=list)
