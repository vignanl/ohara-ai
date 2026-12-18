from typing import List
from mimamsa.embedder.base import Embedder


class OpenAIEmbedder(Embedder):
    """WARNING: document content is sent to OpenAI servers."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-small"):
        import openai
        self.client = openai.OpenAI(api_key=api_key)
        self.model = model

    def embed(self, texts: List[str]) -> List[List[float]]:
        response = self.client.embeddings.create(input=texts, model=self.model)
        return [item.embedding for item in response.data]
