from typing import List
from mimamsa.embedder.base import Embedder
from mimamsa.store.base import VectorStore
from mimamsa.reranker.base import Reranker
from mimamsa.models import RankedChunk


class RetrievalPipeline:
    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        reranker: Reranker,
        top_k_retrieve: int = 20,
        top_k_rerank: int = 5,
    ):
        self.embedder = embedder
        self.store = store
        self.reranker = reranker
        self.top_k_retrieve = top_k_retrieve
        self.top_k_rerank = top_k_rerank

    def retrieve(self, query: str, top_k: int | None = None, top_k_retrieve: int | None = None) -> List[RankedChunk]:
        query_embedding = self.embedder.embed([query])[0]
        candidates = self.store.search(query_embedding, top_k=top_k_retrieve or self.top_k_retrieve)
        return self.reranker.rerank(query, candidates, top_k=top_k or self.top_k_rerank)
