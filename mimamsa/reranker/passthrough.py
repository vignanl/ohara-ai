from typing import List
from mimamsa.reranker.base import Reranker
from mimamsa.models import RetrievedChunk, RankedChunk


class PassthroughReranker(Reranker):
    def rerank(self, query: str, chunks: List[RetrievedChunk], top_k: int = 5) -> List[RankedChunk]:
        return [
            RankedChunk(chunk=rc.chunk, vector_score=rc.score, rerank_score=rc.score)
            for rc in chunks[:top_k]
        ]
