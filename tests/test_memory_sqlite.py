"""Tests for SQLiteConversationMemory."""
from __future__ import annotations

import tempfile
import os

import pytest

from mimamsa.memory.sqlite import SQLiteConversationMemory
from mimamsa.models import Message


@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "test_memory.db")


@pytest.fixture
def mem(db_path):
    return SQLiteConversationMemory(db_path=db_path)


class TestSQLiteConversationMemory:
    def test_add_and_get(self, mem):
        mem.add("conv1", Message(role="user", content="hello"))
        mem.add("conv1", Message(role="assistant", content="hi there"))
        messages = mem.get("conv1")
        assert len(messages) == 2
        assert messages[0].role == "user"
        assert messages[0].content == "hello"
        assert messages[1].role == "assistant"
        assert messages[1].content == "hi there"

    def test_get_returns_chronological_order(self, mem):
        for i in range(5):
            mem.add("conv1", Message(role="user", content=f"msg{i}"))
        messages = mem.get("conv1", last_n=5)
        contents = [m.content for m in messages]
        assert contents == ["msg0", "msg1", "msg2", "msg3", "msg4"]

    def test_get_last_n_limits_results(self, mem):
        for i in range(10):
            mem.add("conv1", Message(role="user", content=f"msg{i}"))
        messages = mem.get("conv1", last_n=3)
        assert len(messages) == 3
        # Should be the 3 most recent, in chronological order
        assert messages[-1].content == "msg9"
        assert messages[0].content == "msg7"

    def test_empty_conversation_returns_empty_list(self, mem):
        assert mem.get("nonexistent") == []

    def test_clear_removes_all_messages(self, mem):
        mem.add("conv1", Message(role="user", content="hello"))
        mem.add("conv1", Message(role="assistant", content="hi"))
        mem.clear("conv1")
        assert mem.get("conv1") == []

    def test_clear_does_not_affect_other_conversations(self, mem):
        mem.add("conv1", Message(role="user", content="hello"))
        mem.add("conv2", Message(role="user", content="world"))
        mem.clear("conv1")
        assert mem.get("conv1") == []
        assert len(mem.get("conv2")) == 1

    def test_multiple_conversations_isolated(self, mem):
        mem.add("conv1", Message(role="user", content="msg-a"))
        mem.add("conv2", Message(role="user", content="msg-b"))
        assert mem.get("conv1")[0].content == "msg-a"
        assert mem.get("conv2")[0].content == "msg-b"

    def test_persists_across_instances(self, db_path):
        m1 = SQLiteConversationMemory(db_path=db_path)
        m1.add("conv1", Message(role="user", content="persisted"))
        m2 = SQLiteConversationMemory(db_path=db_path)
        messages = m2.get("conv1")
        assert len(messages) == 1
        assert messages[0].content == "persisted"

    def test_timestamp_stored(self, mem):
        mem.add("conv1", Message(role="user", content="hello"))
        msg = mem.get("conv1")[0]
        assert msg.timestamp is not None
