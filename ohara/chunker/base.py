from abc import ABC, abstractmethod
from typing import List
from ohara.models import Chunk


class Chunker(ABC):
    @abstractmethod
    def chunk(self, text: str, doc_metadata: dict) -> List[Chunk]: ...
