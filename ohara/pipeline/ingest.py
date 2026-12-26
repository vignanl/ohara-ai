from __future__ import annotations

from datetime import datetime, timezone

from ohara.chunker.small2big import SmallToBigSplitter
from ohara.chunker.tiered import TieredChunker
from ohara.converters._utils import strip_fences
from ohara.converters.base import ConverterRegistry
from ohara.embedder.base import Embedder
from ohara.models import DocumentMeta, IngestionStats, RawDocument
from ohara.pipeline.enrich import EnrichmentPipeline
from ohara.router.retrieval_router import assign_tier
from ohara.sources.base import DocumentSource
from ohara.store.base import VectorStore
from ohara.store.read_units import SQLiteReadUnitStore
from ohara.store.sqlite_index import DocRecord, SQLiteDocIndex


class IngestionPipeline:
    def __init__(
        self,
        source: DocumentSource | None,
        converter_registry: ConverterRegistry,
        tiered_chunker: TieredChunker,
        embedder: Embedder,
        store: VectorStore,
        doc_index: SQLiteDocIndex | None = None,
        enrichment: EnrichmentPipeline | None = None,
        splitter: SmallToBigSplitter | None = None,
        read_units: SQLiteReadUnitStore | None = None,
    ):
        if (splitter is None) != (read_units is None):
            raise ValueError("small2big needs both a splitter and a read-unit store")
        self.source = source
        self.converter_registry = converter_registry
        self.tiered_chunker = tiered_chunker
        self.embedder = embedder
        self.store = store
        self.doc_index = doc_index
        self.enrichment = enrichment
        self.splitter = splitter
        self.read_units = read_units

    def run(self, force_reindex: bool = False) -> IngestionStats:
        stats = IngestionStats()

        for meta in self.source.list_documents():
            if not force_reindex and self.store.exists(meta.id):
                stats.skipped += 1
                continue
            error = self.ingest_one(meta)
            if error is None:
                stats.indexed += 1
            else:
                stats.errors.append((meta.path, error))

        return stats

    def ingest_one(self, meta: DocumentMeta, raw: RawDocument | None = None) -> str | None:
        """
        Convert, enrich, chunk, embed and store one document. Returns an error message or None.
        Pass `raw` when the bytes are already in hand; otherwise they are fetched from self.source.
        """
        if not self.converter_registry.can_handle(meta.mime_type):
            return f"No converter for MIME type: {meta.mime_type}"

        try:
            if raw is None:
                raw = self.source.fetch(meta)
            converter = self.converter_registry.get(meta.mime_type)
            hybrid_doc = converter.convert(raw)

            if not hybrid_doc.full_content.strip():
                return "Empty document after conversion"

            if self.enrichment is not None:
                self.enrichment.run(hybrid_doc)

            tier = assign_tier(
                hybrid_doc,
                self.tiered_chunker.tier1_threshold,
                self.tiered_chunker.tier2_threshold,
            )

            doc_metadata = {
                "id": meta.id,
                "path": meta.path,
                "source": meta.source,
                "mime_type": meta.mime_type,
                "has_tables": hybrid_doc.has_tables,
                "page_count": len(hybrid_doc.pages),
                "prose_token_count": hybrid_doc.prose_token_count,
                "tier": tier,
                # enrichment fields (present only when EnrichmentPipeline ran)
                **{k: v for k, v in hybrid_doc.meta.metadata.items()
                   if k in ("category", "doc_date") and v is not None},
                # key_phrases stored as CSV — ChromaDB only accepts scalar values
                **({"key_phrases": ", ".join(hybrid_doc.meta.metadata["key_phrases"])}
                   if hybrid_doc.meta.metadata.get("key_phrases") else {}),
            }

            if self.splitter is not None:
                # Search small, read whole: search units are embedded as written (table
                # rows included); the read units they point to go to SQLite first, so a
                # search hit always finds its parent.
                read_units, chunks = self.splitter.split(hybrid_doc, doc_metadata)
                if not chunks:
                    return "No chunks produced after conversion"
                embeddings = self.embedder.embed([c.text for c in chunks])
                self.read_units.replace(meta.id, read_units, chunks)
                self.store.delete(meta.id)   # drop vectors of an earlier split of this content
            else:
                chunks = self.tiered_chunker.chunk(hybrid_doc, doc_metadata)
                if not chunks:
                    return "No chunks produced after conversion"
                # Embed prose-only text; full text (with fences) is stored in ChromaDB
                embed_texts = [strip_fences(c.text) or c.text for c in chunks]
                embeddings = self.embedder.embed(embed_texts)

            # Order matters: vectors first, then the SQLite record. If we crash in between,
            # the next folder sync sees no record and re-ingests (upsert is idempotent).
            self.store.upsert(chunks, embeddings)

            if self.doc_index is not None:
                enriched = hybrid_doc.meta.metadata
                kp = enriched.get("key_phrases")
                self.doc_index.upsert(DocRecord(
                    id=meta.id,
                    path=meta.path,
                    source=meta.source,
                    mime_type=meta.mime_type,
                    has_tables=hybrid_doc.has_tables,
                    tier=tier,
                    page_count=len(hybrid_doc.pages),
                    prose_token_count=hybrid_doc.prose_token_count,
                    indexed_at=datetime.now(timezone.utc),
                    category=enriched.get("category"),
                    doc_date=enriched.get("doc_date"),
                    key_phrases=", ".join(kp) if kp else None,
                    size_bytes=meta.size_bytes,
                    modified_at=meta.modified_at,
                ))
            return None

        except Exception as e:
            return str(e)
