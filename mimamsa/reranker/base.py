from abc import ABC, abstractmethod
from typing import List
from mimamsa.models import RetrievedChunk, RankedChunk


class Reranker(ABC):
    @abstractmethod
    def rerank(self, query: str, chunks: List[RetrievedChunk], top_k: int = 5) -> List[RankedChunk]: ...
