import pytest
import tempfile
import os
from mimamsa.sources.local import LocalFileSystemSource
from mimamsa.loaders.registry import LoaderRegistry
from mimamsa.chunker.recursive import RecursiveTextChunker
from mimamsa.models import RawDocument, DocumentMeta


def test_local_source_finds_files(tmp_path):
    (tmp_path / "a.txt").write_text("Hello world")
    (tmp_path / "b.md").write_text("# Title\nSome content")
    (tmp_path / "skip.csv").write_text("a,b,c")

    source = LocalFileSystemSource(str(tmp_path), [".txt", ".md"])
    docs = source.list_documents()
    assert len(docs) == 2
    paths = {d.path for d in docs}
    assert any("a.txt" in p for p in paths)
    assert any("b.md" in p for p in paths)


def test_local_source_doc_id_stable(tmp_path):
    f = tmp_path / "doc.txt"
    f.write_text("Stable content")
    source = LocalFileSystemSource(str(tmp_path), [".txt"])
    docs1 = source.list_documents()
    docs2 = source.list_documents()
    assert docs1[0].id == docs2[0].id


def test_text_loader():
    registry = LoaderRegistry.default()
    loader = registry.get("text/plain")
    from datetime import datetime
    meta = DocumentMeta(
        id="x", source="local", path="/test.txt",
        mime_type="text/plain", modified_at=datetime.now(), size_bytes=5
    )
    raw = RawDocument(meta=meta, content=b"Hello world")
    assert loader.load(raw) == "Hello world"


def test_unknown_mime_raises():
    registry = LoaderRegistry.default()
    with pytest.raises(ValueError, match="No loader registered"):
        registry.get("application/x-unknown")
