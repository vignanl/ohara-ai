from abc import ABC, abstractmethod
from typing import List
from ohara.models import Chunk, RetrievedChunk


class VectorStore(ABC):
    @abstractmethod
    def upsert(self, chunks: List[Chunk], embeddings: List[List[float]]) -> None: ...

    @abstractmethod
    def exists(self, doc_id: str) -> bool: ...

    @abstractmethod
    def search(self, query_embedding: List[float], top_k: int = 10) -> List[RetrievedChunk]: ...

    @abstractmethod
    def get_scored(self, ids: List[str], query_embedding: List[float]) -> List[RetrievedChunk]:
        """The chunks with these ids (missing ones left out), scored as `search` would, in the order given."""

    @abstractmethod
    def delete(self, doc_id: str) -> None: ...

    @abstractmethod
    def list_doc_ids(self) -> set[str]:
        """Every document id that has at least one chunk in the store."""

    @abstractmethod
    def update_doc_metadata(self, doc_id: str, patch: dict) -> None:
        """Merge `patch` into the metadata of every chunk of `doc_id` (e.g. after a file move)."""
