"""
Search small, read whole (docs/DESIGN.md, section 5).

A document is split twice:

- Read units: what the LLM reads. A document that fits the read-whole limit is one read
  unit. A longer one is split along its own structure: one unit per page or sheet, and a
  page that is still too long is split on headings, then into prose pieces. Tables are
  never split.
- Search units: what is embedded and reranked. Small pieces (about `unit_words` words) of
  each read unit, each pointing to its read unit by `parent_id`. Table rows are written
  out as "header: value" text, so table content is searchable. Each search unit starts
  with a short breadcrumb (file name, page or sheet) so a piece is not anonymous.

Sizes are estimated tokens with tables included (`estimate_tokens`), not prose words.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from ohara.chunker.recursive import RecursiveTextChunker
from ohara.chunker.tiered import _split_fence_segments, _split_on_headings
from ohara.models import Chunk, HybridDocument

_FENCE_OPEN = "```ohara-table"


def estimate_tokens(text: str) -> int:
    """
    Rough token count: 3 characters per token. Deliberately pessimistic: measured on the
    personal_in documents, BERT-style tokenizers give 2.7 (table JSON) to 3.8 (prose)
    characters per token, and LLM tokenizers are usually more efficient than that.
    """
    return math.ceil(len(text) / 3)


@dataclass
class _Piece:
    """Part of a read unit that search units are cut from, with its own location."""
    text: str
    page_number: int | None
    sheet_name: str | None


@dataclass
class _ReadUnit:
    kind: str                       # "full_doc" | "page" | "section"
    pieces: list[_Piece] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n\n---\n\n".join(p.text for p in self.pieces)

    @property
    def page_number(self) -> int | None:
        return self.pieces[0].page_number if len(self.pieces) == 1 else None

    @property
    def sheet_name(self) -> str | None:
        return self.pieces[0].sheet_name if len(self.pieces) == 1 else None


def _table_rows_as_text(fence: str) -> tuple[str | None, list[str]]:
    """Parse an ohara-table fence into (sheet, one 'header: value; ...' line per row)."""
    body = fence[len(_FENCE_OPEN):].strip()
    if body.endswith("```"):
        body = body[:-3]
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return None, [body]
    headers = payload.get("headers") or []
    lines = []
    for row in payload.get("rows") or []:
        cells = [f"{h}: {row.get(h)}" for h in headers
                 if row.get(h) is not None and str(row.get(h)).strip() != ""]
        if cells:
            lines.append("; ".join(cells))
    return payload.get("sheet"), lines


class SmallToBigSplitter:
    def __init__(
        self,
        read_whole_tokens: int = 3000,
        max_read_tokens: int = 2000,
        unit_words: int = 120,
        unit_overlap: int = 20,
    ) -> None:
        self.read_whole_tokens = read_whole_tokens
        self.max_read_tokens = max_read_tokens
        self.unit_words = unit_words
        self.prose = RecursiveTextChunker(chunk_size=unit_words, chunk_overlap=unit_overlap)
        # Oversized page sections are cut into prose pieces of about this many words
        self.section_prose = RecursiveTextChunker(
            chunk_size=max(1, int(max_read_tokens * 0.6)), chunk_overlap=0
        )

    # ------------------------------------------------------------------
    # Read units
    # ------------------------------------------------------------------

    def _read_units(self, doc: HybridDocument) -> list[_ReadUnit]:
        pieces = [_Piece(p.content, p.page_number, p.sheet_name) for p in doc.pages
                  if p.content.strip()]
        if estimate_tokens(doc.full_content) <= self.read_whole_tokens:
            return [_ReadUnit("full_doc", pieces)]

        units: list[_ReadUnit] = []
        for piece in pieces:
            if estimate_tokens(piece.text) <= self.max_read_tokens:
                units.append(_ReadUnit("page", [piece]))
            else:
                units.extend(
                    _ReadUnit("section", [_Piece(t, piece.page_number, piece.sheet_name)])
                    for t in self._split_page(piece.text)
                )
        return units

    def _split_page(self, text: str) -> list[str]:
        """Headings first, merged greedily up to the limit; then prose pieces; tables whole."""
        parts: list[str] = []
        for section in _split_on_headings(text) or [text]:
            if estimate_tokens(section) <= self.max_read_tokens:
                parts.append(section)
                continue
            for seg_type, seg in _split_fence_segments(section):
                if seg_type == "table":
                    parts.append(seg)
                elif seg.strip():
                    parts.extend(c.text for c in self.section_prose.chunk(seg.strip(), {}))

        # A short leftover (a heading or a line above a table) always joins its neighbour
        tiny = self.max_read_tokens // 10
        merged: list[str] = []
        for part in parts:
            joined = merged[-1] + "\n\n" + part if merged else part
            if merged and (estimate_tokens(joined) <= self.max_read_tokens
                           or estimate_tokens(merged[-1]) <= tiny
                           or estimate_tokens(part) <= tiny):
                merged[-1] = merged[-1] + "\n\n" + part
            else:
                merged.append(part)
        return merged

    # ------------------------------------------------------------------
    # Search units
    # ------------------------------------------------------------------

    def _search_texts(self, piece: _Piece) -> list[tuple[str, str]]:
        """(chunk_type, body) for every search unit cut from one piece."""
        out: list[tuple[str, str]] = []
        for seg_type, seg in _split_fence_segments(piece.text):
            if seg_type == "prose":
                if seg.strip():
                    out.extend(("prose", c.text) for c in self.prose.chunk(seg.strip(), {}))
                continue
            sheet, lines = _table_rows_as_text(seg)
            label = f"Table ({sheet})" if sheet else "Table"
            group: list[str] = []
            words = 0
            for line in lines:
                group.append(line)
                words += len(line.split())
                if words >= self.unit_words:
                    out.append(("table_rows", label + "\n" + "\n".join(group)))
                    group, words = [], 0
            if group:
                out.append(("table_rows", label + "\n" + "\n".join(group)))
        return out

    @staticmethod
    def _breadcrumb(filename: str, piece: _Piece) -> str:
        crumb = f"Document: {filename}"
        if piece.sheet_name:
            crumb += f" | Sheet: {piece.sheet_name}"
        elif piece.page_number is not None:
            crumb += f" | Page {piece.page_number}"
        return crumb

    # ------------------------------------------------------------------

    def split(self, doc: HybridDocument, doc_metadata: dict) -> tuple[list[Chunk], list[Chunk]]:
        """Return (read_units, search_units). Search units carry parent_id in metadata."""
        doc_id = doc_metadata["id"]
        path = doc_metadata.get("path", "")
        filename = Path(path).name or doc_id[:12]
        base = {
            "source_path": path,
            "source": doc_metadata.get("source", "local"),
            "index_mode": "small2big",
        }

        read_units: list[Chunk] = []
        search_units: list[Chunk] = []
        for r_idx, unit in enumerate(self._read_units(doc)):
            parent_id = f"{doc_id}::read_{r_idx}"
            unit_text = unit.text
            read_units.append(Chunk(
                id=parent_id,
                doc_id=doc_id,
                text=unit_text,
                metadata={
                    **base,
                    "chunk_index": r_idx,
                    "chunk_type": unit.kind,
                    "has_tables": _FENCE_OPEN in unit_text,
                    "page_number": unit.page_number if unit.page_number is not None else -1,
                    "sheet_name": unit.sheet_name or "",
                    "tokens_est": estimate_tokens(unit_text),
                },
                chunk_type=unit.kind,
            ))
            for piece in unit.pieces:
                crumb = self._breadcrumb(filename, piece)
                for chunk_type, body in self._search_texts(piece):
                    s_idx = len(search_units)
                    search_units.append(Chunk(
                        id=f"{doc_id}::search_{s_idx}",
                        doc_id=doc_id,
                        text=f"{crumb}\n{body}",
                        metadata={
                            **base,
                            "chunk_index": s_idx,
                            "chunk_type": chunk_type,
                            "parent_id": parent_id,
                            "parent_index": r_idx,
                            "has_tables": chunk_type == "table_rows",
                            "page_number": piece.page_number if piece.page_number is not None else -1,
                            "sheet_name": piece.sheet_name or "",
                        },
                        chunk_type=chunk_type,
                    ))
        return read_units, search_units
