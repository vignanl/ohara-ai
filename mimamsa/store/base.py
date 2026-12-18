from abc import ABC, abstractmethod
from typing import List
from mimamsa.models import Chunk, RetrievedChunk


class VectorStore(ABC):
    @abstractmethod
    def upsert(self, chunks: List[Chunk], embeddings: List[List[float]]) -> None: ...

    @abstractmethod
    def exists(self, doc_id: str) -> bool: ...

    @abstractmethod
    def search(self, query_embedding: List[float], top_k: int = 10) -> List[RetrievedChunk]: ...

    @abstractmethod
    def delete(self, doc_id: str) -> None: ...
