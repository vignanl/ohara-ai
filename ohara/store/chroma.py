from typing import List
import chromadb
import numpy as np
from ohara.store.base import VectorStore
from ohara.models import Chunk, RetrievedChunk


class ChromaVectorStore(VectorStore):
    def __init__(self, persist_dir: str = "./data/chroma", collection_name: str = "ohara"):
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

    def get_scored(self, ids: List[str], query_embedding: List[float]) -> List[RetrievedChunk]:
        if not ids:
            return []
        got = self.collection.get(ids=ids, include=["documents", "metadatas", "embeddings"])
        q = np.asarray(query_embedding, dtype=float)
        found = {}
        for i, chunk_id in enumerate(got["ids"]):
            v = np.asarray(got["embeddings"][i], dtype=float)
            norm = float(np.linalg.norm(q) * np.linalg.norm(v))
            meta = got["metadatas"][i]
            found[chunk_id] = RetrievedChunk(
                chunk=Chunk(id=chunk_id, doc_id=meta["doc_id"], text=got["documents"][i], metadata=meta),
                score=float(q @ v) / norm if norm else 0.0,
            )
        return [found[i] for i in ids if i in found]

    def delete(self, doc_id: str) -> None:
        self.collection.delete(where={"doc_id": {"$eq": doc_id}})

    def list_doc_ids(self) -> set[str]:
        result = self.collection.get(include=["metadatas"])
        return {m["doc_id"] for m in result["metadatas"] if m and "doc_id" in m}

    def update_doc_metadata(self, doc_id: str, patch: dict) -> None:
        result = self.collection.get(where={"doc_id": {"$eq": doc_id}}, include=["metadatas"])
        if not result["ids"]:
            return
        self.collection.update(
            ids=result["ids"],
            metadatas=[{**m, **patch} for m in result["metadatas"]],
        )
