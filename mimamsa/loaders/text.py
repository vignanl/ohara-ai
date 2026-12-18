from mimamsa.loaders.base import DocumentLoader
from mimamsa.models import RawDocument


class TextLoader(DocumentLoader):
    def load(self, doc: RawDocument) -> str:
        return doc.content.decode("utf-8", errors="replace")
