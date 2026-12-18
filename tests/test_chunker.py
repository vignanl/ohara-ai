import pytest
from mimamsa.chunker.recursive import RecursiveTextChunker


def test_basic_chunking():
    chunker = RecursiveTextChunker(chunk_size=10, chunk_overlap=2)
    text = " ".join([f"word{i}" for i in range(50)])
    chunks = chunker.chunk(text, {"id": "test123", "path": "/test.txt", "source": "local"})
    assert len(chunks) > 1
    for c in chunks:
        assert c.doc_id == "test123"
        assert c.id.startswith("test123::chunk_")


def test_chunk_ids_are_unique():
    chunker = RecursiveTextChunker(chunk_size=10, chunk_overlap=2)
    text = " ".join([f"word{i}" for i in range(100)])
    chunks = chunker.chunk(text, {"id": "doc1", "path": "/doc.txt", "source": "local"})
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids))


def test_short_text_single_chunk():
    chunker = RecursiveTextChunker(chunk_size=512, chunk_overlap=64)
    text = "This is a short document."
    chunks = chunker.chunk(text, {"id": "short", "path": "/short.txt", "source": "local"})
    assert len(chunks) == 1
    assert "This is a short document" in chunks[0].text


def test_empty_text():
    chunker = RecursiveTextChunker(chunk_size=512, chunk_overlap=64)
    chunks = chunker.chunk("", {"id": "empty", "path": "/empty.txt", "source": "local"})
    assert chunks == []


def test_paragraph_split():
    chunker = RecursiveTextChunker(chunk_size=5, chunk_overlap=1)
    text = "one two three four five\n\nsix seven eight nine ten\n\neleven twelve"
    chunks = chunker.chunk(text, {"id": "para", "path": "/para.txt", "source": "local"})
    assert len(chunks) >= 2
