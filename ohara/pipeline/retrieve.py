from typing import List
from ohara.chunker.small2big import estimate_tokens
from ohara.embedder.base import Embedder
from ohara.store.base import VectorStore
from ohara.reranker.base import Reranker
from ohara.models import Chunk, RankedChunk


class RetrievalPipeline:
    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        reranker: Reranker,
        top_k_retrieve: int = 20,
        top_k_rerank: int = 5,
        read_units=None,
    ):
        self.embedder = embedder
        self.store = store
        self.reranker = reranker
        self.top_k_retrieve = top_k_retrieve
        self.top_k_rerank = top_k_rerank
        self.read_units = read_units   # SQLiteReadUnitStore in small2big mode, else None

    def retrieve(self, query: str, top_k: int | None = None, top_k_retrieve: int | None = None) -> List[RankedChunk]:
        query_embedding = self.embedder.embed_query(query)
        candidates = self.store.search(query_embedding, top_k=top_k_retrieve or self.top_k_retrieve)
        return self.reranker.rerank(query, candidates, top_k=top_k or self.top_k_rerank)

    def expand(self, hits: List[RankedChunk], max_units: int, budget_tokens: int) -> List[RankedChunk]:
        """
        Search small, read whole: replace each ranked search unit with its read unit.

        Read units are taken in the order of their best search unit, each once, until
        `max_units` or `budget_tokens` is reached. A unit that does not fit is skipped and
        smaller ones after it can still fill the budget; the first unit is always kept.
        A hit with no parent (indexed in tiered mode) is used as it is.
        """
        best: dict[str, RankedChunk] = {}
        for h in hits:
            key = h.chunk.metadata.get("parent_id") or h.chunk.id
            best.setdefault(key, h)
        parents = self.read_units.get_many(
            [k for k, h in best.items() if h.chunk.metadata.get("parent_id")]
        )

        out: List[RankedChunk] = []
        used = 0
        for key, h in best.items():
            if h.chunk.metadata.get("parent_id"):
                parent = parents.get(key)
                if parent is None:
                    continue   # deleted between search and read
                chunk = Chunk(
                    id=parent.id,
                    doc_id=parent.doc_id,
                    text=parent.text,
                    metadata={**parent.metadata,
                              "source_path": h.chunk.metadata.get("source_path", ""),
                              "source": h.chunk.metadata.get("source", "local")},
                    chunk_type=parent.chunk_type,
                )
            else:
                chunk = h.chunk
            tokens = estimate_tokens(chunk.text)
            if out and used + tokens > budget_tokens:
                continue
            out.append(RankedChunk(chunk=chunk, vector_score=h.vector_score, rerank_score=h.rerank_score))
            used += tokens
            if len(out) >= max_units:
                break
        return out
