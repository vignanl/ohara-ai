from typing import List
from sentence_transformers import CrossEncoder
from mimamsa.reranker.base import Reranker
from mimamsa.models import RetrievedChunk, RankedChunk


class CrossEncoderReranker(Reranker):
    """Downloads ~278MB model on first use from HuggingFace."""

    def __init__(self, model: str = "BAAI/bge-reranker-base"):
        self.model = CrossEncoder(model)

    def rerank(self, query: str, chunks: List[RetrievedChunk], top_k: int = 5) -> List[RankedChunk]:
        pairs = [(query, chunk.chunk.text) for chunk in chunks]
        scores = self.model.predict(pairs)
        ranked = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)
        return [
            RankedChunk(chunk=rc.chunk, vector_score=rc.score, rerank_score=float(score))
            for rc, score in ranked[:top_k]
        ]
