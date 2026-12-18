from abc import ABC, abstractmethod
from typing import List
from mimamsa.models import Message


class ConversationMemory(ABC):
    @abstractmethod
    def add(self, conversation_id: str, message: Message) -> None: ...

    @abstractmethod
    def get(self, conversation_id: str, last_n: int = 6) -> List[Message]: ...

    @abstractmethod
    def clear(self, conversation_id: str) -> None: ...
