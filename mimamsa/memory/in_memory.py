from collections import defaultdict
from typing import Dict, List
from mimamsa.memory.base import ConversationMemory
from mimamsa.models import Message


class InMemoryConversationMemory(ConversationMemory):
    """In-process only — does not persist across server restarts."""

    def __init__(self):
        self._store: Dict[str, List[Message]] = defaultdict(list)

    def add(self, conversation_id: str, message: Message) -> None:
        self._store[conversation_id].append(message)

    def get(self, conversation_id: str, last_n: int = 6) -> List[Message]:
        return self._store[conversation_id][-last_n:]

    def clear(self, conversation_id: str) -> None:
        self._store[conversation_id] = []
