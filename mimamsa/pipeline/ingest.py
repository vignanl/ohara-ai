from __future__ import annotations

from datetime import datetime, timezone

from mimamsa.chunker.tiered import TieredChunker
from mimamsa.converters._utils import strip_fences
from mimamsa.converters.base import ConverterRegistry
from mimamsa.embedder.base import Embedder
from mimamsa.models import IngestionStats
from mimamsa.pipeline.enrich import EnrichmentPipeline
from mimamsa.router.retrieval_router import assign_tier
from mimamsa.sources.base import DocumentSource
from mimamsa.store.base import VectorStore
from mimamsa.store.sqlite_index import DocRecord, SQLiteDocIndex


class IngestionPipeline:
    def __init__(
        self,
        source: DocumentSource,
        converter_registry: ConverterRegistry,
        tiered_chunker: TieredChunker,
        embedder: Embedder,
        store: VectorStore,
        doc_index: SQLiteDocIndex | None = None,
        enrichment: EnrichmentPipeline | None = None,
    ):
        self.source = source
        self.converter_registry = converter_registry
        self.tiered_chunker = tiered_chunker
        self.embedder = embedder
        self.store = store
        self.doc_index = doc_index
        self.enrichment = enrichment

    def run(self, force_reindex: bool = False) -> IngestionStats:
        stats = IngestionStats()

        for meta in self.source.list_documents():
            if not force_reindex and self.store.exists(meta.id):
                stats.skipped += 1
                continue

            if not self.converter_registry.can_handle(meta.mime_type):
                stats.errors.append((meta.path, f"No converter for MIME type: {meta.mime_type}"))
                continue

            try:
                raw = self.source.fetch(meta)
                converter = self.converter_registry.get(meta.mime_type)
                hybrid_doc = converter.convert(raw)

                if not hybrid_doc.full_content.strip():
                    stats.errors.append((meta.path, "Empty document after conversion"))
                    continue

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

                chunks = self.tiered_chunker.chunk(hybrid_doc, doc_metadata)

                if not chunks:
                    stats.errors.append((meta.path, "No chunks produced after conversion"))
                    continue

                # Embed prose-only text; full text (with fences) is stored in ChromaDB
                embed_texts = [strip_fences(c.text) or c.text for c in chunks]
                embeddings = self.embedder.embed(embed_texts)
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
                    ))

                stats.indexed += 1

            except Exception as e:
                stats.errors.append((meta.path, str(e)))

        return stats
