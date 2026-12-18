from typing import List
from sentence_transformers import CrossEncoder
from ohara.reranker.base import Reranker
from ohara.models import RetrievedChunk, RankedChunk


class CrossEncoderReranker(Reranker):
    """Downloads ~278MB model on first use from HuggingFace."""

    def __init__(self, model: str = "BAAI/bge-reranker-base", device: str | None = "cpu"):
        # CPU by default: on Apple Silicon the GPU (mps) is shared with Ollama, and on 8 GB
        # machines the two together run out of GPU memory. Measured on an M1: mps 1.9 s vs
        # cpu 2.3 s for 16 candidates, so CPU costs little. device=None lets torch choose.
        self.model = CrossEncoder(model, device=device)

    def rerank(self, query: str, chunks: List[RetrievedChunk], top_k: int = 5) -> List[RankedChunk]:
        pairs = [(query, chunk.chunk.text) for chunk in chunks]
        scores = self.model.predict(pairs)
        ranked = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)
        return [
            RankedChunk(chunk=rc.chunk, vector_score=rc.score, rerank_score=float(score))
            for rc, score in ranked[:top_k]
        ]
