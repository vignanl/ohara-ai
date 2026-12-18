from __future__ import annotations

import re

from mimamsa.chunker.base import Chunker
from mimamsa.models import Chunk, HybridDocument, HybridPage
from mimamsa.router.retrieval_router import Tier, assign_tier

_FENCE_OPEN = "```mimamsa-table"
_HEADING_RE = re.compile(r"^#{1,6} .+", re.MULTILINE)


def _split_fence_segments(text: str) -> list[tuple[str, str]]:
    """Split text into alternating ('prose', ...) and ('table', ...) segments."""
    segments: list[tuple[str, str]] = []
    remaining = text

    while remaining:
        idx = remaining.find(_FENCE_OPEN)
        if idx == -1:
            if remaining.strip():
                segments.append(("prose", remaining))
            break
        if idx > 0:
            segments.append(("prose", remaining[:idx]))
        after_open = remaining[idx + len(_FENCE_OPEN):]
        close_idx = after_open.find("\n```")
        if close_idx == -1:
            segments.append(("prose", remaining[idx:]))
            break
        fence_block = f"{_FENCE_OPEN}{after_open[:close_idx]}\n```"
        segments.append(("table", fence_block))
        remaining = after_open[close_idx + 4:]

    return segments


def _split_on_headings(text: str) -> list[str]:
    """Split on Markdown heading boundaries, attaching each heading to its content."""
    positions = [m.start() for m in _HEADING_RE.finditer(text)]
    if not positions:
        return [text] if text.strip() else []

    sections: list[str] = []
    if positions[0] > 0:
        pre = text[: positions[0]].strip()
        if pre:
            sections.append(pre)
    for i, pos in enumerate(positions):
        end = positions[i + 1] if i + 1 < len(positions) else len(text)
        section = text[pos:end].strip()
        if section:
            sections.append(section)
    return sections


class TieredChunker:
    """
    Replaces _fence_aware_chunks() in IngestionPipeline.

    T1 (prose_token_count < tier1_threshold):
        Entire document → one chunk. Best for short receipts / brief notes.

    T2 (prose_token_count < tier2_threshold):
        One chunk per HybridPage. Tables within a page are kept atomic.

    T3 (prose_token_count >= tier2_threshold):
        Each page split on Markdown heading boundaries; each section
        then processed fence-aware, with prose further chunked by
        the delegate prose_chunker.
    """

    def __init__(
        self,
        prose_chunker: Chunker,
        tier1_threshold: int = 2000,
        tier2_threshold: int = 8000,
    ) -> None:
        self.prose_chunker = prose_chunker
        self.tier1_threshold = tier1_threshold
        self.tier2_threshold = tier2_threshold

    def chunk(self, hybrid_doc: HybridDocument, doc_metadata: dict) -> list[Chunk]:
        tier = assign_tier(hybrid_doc, self.tier1_threshold, self.tier2_threshold)
        if tier == "T1":
            raw = self._t1(hybrid_doc, doc_metadata)
        elif tier == "T2":
            raw = self._t2(hybrid_doc, doc_metadata)
        else:
            raw = self._t3(hybrid_doc, doc_metadata)

        doc_id = doc_metadata["id"]
        for i, chunk in enumerate(raw):
            chunk.id = f"{doc_id}::chunk_{i}"
            chunk.metadata["chunk_index"] = i
            chunk.metadata["tier"] = tier
            chunk.metadata["chunk_type"] = chunk.chunk_type
        return raw

    # ------------------------------------------------------------------
    # Tier implementations
    # ------------------------------------------------------------------

    def _t1(self, doc: HybridDocument, meta: dict) -> list[Chunk]:
        return [Chunk(
            id="__placeholder__",
            doc_id=meta["id"],
            text=doc.full_content,
            metadata=self._base_meta(meta, has_tables=doc.has_tables),
            chunk_type="full_doc",
        )]

    def _t2(self, doc: HybridDocument, meta: dict) -> list[Chunk]:
        chunks: list[Chunk] = []
        for page in doc.pages:
            chunks.append(Chunk(
                id="__placeholder__",
                doc_id=meta["id"],
                text=page.content,
                metadata={
                    **self._base_meta(meta, has_tables=page.has_tables),
                    "page_number": page.page_number,
                    "sheet_name": page.sheet_name or "",
                },
                chunk_type="page",
            ))
        return chunks

    def _t3(self, doc: HybridDocument, meta: dict) -> list[Chunk]:
        chunks: list[Chunk] = []
        for page in doc.pages:
            sections = _split_on_headings(page.content)
            if not sections:
                sections = [page.content]
            for section in sections:
                chunks.extend(self._fence_aware_section(section, page, meta))
        return chunks

    def _fence_aware_section(
        self, text: str, page: HybridPage, meta: dict
    ) -> list[Chunk]:
        chunks: list[Chunk] = []
        for seg_type, seg_content in _split_fence_segments(text):
            if seg_type == "prose" and seg_content.strip():
                for c in self.prose_chunker.chunk(seg_content.strip(), meta):
                    c.chunk_type = "heading_section"
                    c.metadata["page_number"] = page.page_number
                    c.metadata["sheet_name"] = page.sheet_name or ""
                    chunks.append(c)
            elif seg_type == "table":
                chunks.append(Chunk(
                    id="__placeholder__",
                    doc_id=meta["id"],
                    text=seg_content,
                    metadata={
                        **self._base_meta(meta, has_tables=True),
                        "page_number": page.page_number,
                        "sheet_name": page.sheet_name or "",
                    },
                    chunk_type="table",
                ))
        return chunks

    @staticmethod
    def _base_meta(doc_metadata: dict, *, has_tables: bool) -> dict:
        return {
            "chunk_index": -1,
            "source_path": doc_metadata.get("path", ""),
            "source": doc_metadata.get("source", "local"),
            "has_tables": has_tables,
        }
