from abc import ABC, abstractmethod
from typing import List


class Embedder(ABC):
    @abstractmethod
    def embed(self, texts: List[str]) -> List[List[float]]:
        """Embed document text."""

    def embed_query(self, query: str) -> List[float]:
        """Embed a question. Models trained with separate query and document prompts override this."""
        return self.embed([query])[0]
