from abc import ABC, abstractmethod
from mimamsa.models import RawDocument


class DocumentLoader(ABC):
    @abstractmethod
    def load(self, doc: RawDocument) -> str: ...
