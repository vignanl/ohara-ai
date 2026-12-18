from typing import List
import chromadb
from mimamsa.store.base import VectorStore
from mimamsa.models import Chunk, RetrievedChunk


class ChromaVectorStore(VectorStore):
    def __init__(self, persist_dir: str = "./data/chroma", collection_name: str = "mimamsa"):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(self, chunks: List[Chunk], embeddings: List[List[float]]) -> None:
        self.collection.upsert(
            ids=[c.id for c in chunks],
            embeddings=embeddings,
            documents=[c.text for c in chunks],
            metadatas=[{**c.metadata, "doc_id": c.doc_id} for c in chunks],
        )

    def exists(self, doc_id: str) -> bool:
        result = self.collection.get(
            where={"doc_id": {"$eq": doc_id}},
            limit=1,
        )
        return len(result["ids"]) > 0

    def search(self, query_embedding: List[float], top_k: int = 10) -> List[RetrievedChunk]:
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        chunks = []
        for i, chunk_id in enumerate(results["ids"][0]):
            chunk = Chunk(
                id=chunk_id,
                doc_id=results["metadatas"][0][i]["doc_id"],
                text=results["documents"][0][i],
                metadata=results["metadatas"][0][i],
            )
            # Chroma returns L2 distance in cosine space; convert to similarity
            score = 1.0 - results["distances"][0][i]
            chunks.append(RetrievedChunk(chunk=chunk, score=score))
        return chunks

    def delete(self, doc_id: str) -> None:
        self.collection.delete(where={"doc_id": {"$eq": doc_id}})
