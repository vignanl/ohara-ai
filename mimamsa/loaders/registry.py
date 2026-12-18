from typing import Dict
from mimamsa.loaders.base import DocumentLoader
from mimamsa.models import RawDocument


class LoaderRegistry:
    def __init__(self):
        self._registry: Dict[str, DocumentLoader] = {}

    def register(self, mime_type: str, loader: DocumentLoader) -> None:
        self._registry[mime_type] = loader

    def get(self, mime_type: str) -> DocumentLoader:
        loader = self._registry.get(mime_type)
        if loader is None:
            raise ValueError(f"No loader registered for mime type: {mime_type}")
        return loader

    @classmethod
    def default(cls) -> "LoaderRegistry":
        from mimamsa.loaders.text import TextLoader
        from mimamsa.loaders.pdf import PDFLoader
        registry = cls()
        registry.register("text/plain", TextLoader())
        registry.register("text/markdown", TextLoader())
        registry.register("application/pdf", PDFLoader())
        return registry
