from abc import ABC, abstractmethod
from typing import List
from mimamsa.models import DocumentMeta, RawDocument


class DocumentSource(ABC):
    @abstractmethod
    def list_documents(self) -> List[DocumentMeta]: ...

    @abstractmethod
    def fetch(self, meta: DocumentMeta) -> RawDocument: ...
