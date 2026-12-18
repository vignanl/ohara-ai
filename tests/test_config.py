import os
import pytest
from ohara.config import OharaConfig


def test_defaults():
    config = OharaConfig()
    assert config.llm_provider == "ollama"
    assert config.embedder_provider == "ollama"
    assert config.chunk_size == 512
    assert config.chunk_overlap == 64
    assert config.top_k_retrieve == 20
    assert config.top_k_rerank == 10
    assert config.server_port == 8042


def test_from_env(monkeypatch):
    monkeypatch.setenv("OHARA_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("OHARA_LLM_MODEL", "claude-haiku-4-5-20251001")
    monkeypatch.setenv("OHARA_CHUNK_SIZE", "256")
    config = OharaConfig.from_env()
    assert config.llm_provider == "anthropic"
    assert config.llm_model == "claude-haiku-4-5-20251001"
    assert config.chunk_size == 256
