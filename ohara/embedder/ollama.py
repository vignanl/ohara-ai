import httpx
from typing import List
from ohara.embedder.base import Embedder


# (query prefix, document prefix) each model family was trained with, from its model card
PROMPTS: dict[str, tuple[str, str]] = {
    "nomic-embed-text": ("search_query: ", "search_document: "),
    "qwen3-embedding": (
        "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:",
        "",
    ),
    "embeddinggemma": ("task: search result | query: ", "title: none | text: "),
}


class OllamaEmbedder(Embedder):
    """Calls Ollama /api/embeddings one text at a time (Ollama has no batch endpoint)."""

    def __init__(
        self,
        model: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
        use_prompts: bool = False,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        family = model.split("/")[-1].split(":")[0]
        self.query_prefix, self.doc_prefix = PROMPTS.get(family, ("", "")) if use_prompts else ("", "")

    def embed(self, texts: List[str]) -> List[List[float]]:
        return self._embed([self.doc_prefix + t for t in texts])

    def embed_query(self, query: str) -> List[float]:
        return self._embed([self.query_prefix + query])[0]

    def _embed(self, texts: List[str]) -> List[List[float]]:
        embeddings = []
        with httpx.Client(timeout=60.0) as client:
            for text in texts:
                response = client.post(
                    f"{self.base_url}/api/embeddings",
                    json={"model": self.model, "prompt": text},
                )
                response.raise_for_status()
                embeddings.append(response.json()["embedding"])
        return embeddings
