import os
import pytest
from mimamsa.config import MimamsaConfig


def test_defaults():
    config = MimamsaConfig()
    assert config.llm_provider == "ollama"
    assert config.embedder_provider == "ollama"
    assert config.chunk_size == 512
    assert config.chunk_overlap == 64
    assert config.top_k_retrieve == 20
    assert config.top_k_rerank == 10
    assert config.server_port == 8042


def test_from_env(monkeypatch):
    monkeypatch.setenv("MIMAMSA_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("MIMAMSA_LLM_MODEL", "claude-haiku-4-5-20251001")
    monkeypatch.setenv("MIMAMSA_CHUNK_SIZE", "256")
    config = MimamsaConfig.from_env()
    assert config.llm_provider == "anthropic"
    assert config.llm_model == "claude-haiku-4-5-20251001"
    assert config.chunk_size == 256
