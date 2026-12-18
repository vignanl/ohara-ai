from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import List

from mimamsa.memory.base import ConversationMemory
from mimamsa.models import Message


class SQLiteConversationMemory(ConversationMemory):
    """
    Persists conversation history to SQLite — survives server restarts.
    Shares the same database file as SQLiteDocIndex.
    """

    _CREATE_TABLE = """
        CREATE TABLE IF NOT EXISTS conversation_messages (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id TEXT NOT NULL,
            role            TEXT NOT NULL,
            content         TEXT NOT NULL,
            created_at      TEXT NOT NULL
        )
    """
    _CREATE_INDEX = """
        CREATE INDEX IF NOT EXISTS idx_conv_messages
        ON conversation_messages (conversation_id, id)
    """

    def __init__(self, db_path: str = "./data/mimamsa.db") -> None:
        self.db_path = db_path
        with self._conn() as conn:
            conn.execute(self._CREATE_TABLE)
            conn.execute(self._CREATE_INDEX)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def add(self, conversation_id: str, message: Message) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO conversation_messages (conversation_id, role, content, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    message.role,
                    message.content,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )

    def get(self, conversation_id: str, last_n: int = 6) -> List[Message]:
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT role, content, created_at FROM conversation_messages
                WHERE conversation_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (conversation_id, last_n),
            ).fetchall()
        # Rows are newest-first; reverse to restore chronological order
        return [
            Message(
                role=r["role"],
                content=r["content"],
                timestamp=datetime.fromisoformat(r["created_at"]),
            )
            for r in reversed(rows)
        ]

    def clear(self, conversation_id: str) -> None:
        with self._conn() as conn:
            conn.execute(
                "DELETE FROM conversation_messages WHERE conversation_id = ?",
                (conversation_id,),
            )
