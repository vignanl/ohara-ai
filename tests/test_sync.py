"""Folder sync: add, edit, move, delete, missing folders, crash recovery."""
from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from ohara.chunker.recursive import RecursiveTextChunker
from ohara.chunker.tiered import TieredChunker
from ohara.config import SUPPORTED_EXTENSIONS
from ohara.converters.base import ConverterRegistry
from ohara.embedder.base import Embedder
from ohara.models import Chunk, RetrievedChunk
from ohara.pipeline.ingest import IngestionPipeline
from ohara.store.base import VectorStore
from ohara.store.sqlite_index import SQLiteDocIndex
from ohara.sync import FolderSync


class FakeEmbedder(Embedder):
    def __init__(self):
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        return [[float(len(t)), 1.0] for t in texts]


class MemoryStore(VectorStore):
    def __init__(self):
        self.chunks: dict[str, Chunk] = {}

    def upsert(self, chunks, embeddings):
        for c in chunks:
            self.chunks[c.id] = c

    def exists(self, doc_id):
        return any(c.doc_id == doc_id for c in self.chunks.values())

    def search(self, query_embedding, top_k=10):
        return [RetrievedChunk(chunk=c, score=1.0) for c in list(self.chunks.values())[:top_k]]

    def get_scored(self, ids, query_embedding):
        return [RetrievedChunk(chunk=self.chunks[i], score=0.5) for i in ids if i in self.chunks]

    def delete(self, doc_id):
        self.chunks = {k: c for k, c in self.chunks.items() if c.doc_id != doc_id}

    def list_doc_ids(self):
        return {c.doc_id for c in self.chunks.values()}

    def update_doc_metadata(self, doc_id, patch):
        for c in self.chunks.values():
            if c.doc_id == doc_id:
                c.metadata.update(patch)

    def paths(self) -> set[str]:
        return {c.metadata.get("source_path") for c in self.chunks.values()}


@pytest.fixture
def env(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    store = MemoryStore()
    embedder = FakeEmbedder()
    index = SQLiteDocIndex(str(tmp_path / "ohara.db"))
    pipeline = IngestionPipeline(
        source=None,
        converter_registry=ConverterRegistry.default(),
        tiered_chunker=TieredChunker(prose_chunker=RecursiveTextChunker(chunk_size=512, chunk_overlap=64)),
        embedder=embedder,
        store=store,
        doc_index=index,
    )
    sync = FolderSync([str(docs)], SUPPORTED_EXTENSIONS, pipeline)
    return docs, store, index, embedder, sync


def _touch_later(path: Path) -> None:
    """Bump mtime so change detection can't miss it on coarse-mtime filesystems."""
    t = time.time() + 5
    os.utime(path, (t, t))


def test_new_files_are_indexed(env):
    docs, store, index, _, sync = env
    (docs / "a.txt").write_text("Policy number HX-123 for health insurance.")
    (docs / "sub").mkdir()
    (docs / "sub" / "b.md").write_text("# Bill\nElectricity bill for March.")

    stats = sync.sync()

    assert stats.added == 2 and not stats.errors
    assert len(index.list_all()) == 2
    assert len(store.list_doc_ids()) == 2


def test_second_pass_is_a_noop_and_skips_rehash(env, monkeypatch):
    docs, _, _, embedder, sync = env
    (docs / "a.txt").write_text("Some content")
    sync.sync()
    calls = embedder.calls

    import hashlib
    def no_hash(*a, **k):
        raise AssertionError("unchanged file was re-hashed")
    monkeypatch.setattr(hashlib, "sha256", no_hash)

    stats = sync.sync()
    assert stats.unchanged == 1 and stats.added == 0
    assert embedder.calls == calls


def test_deleted_file_is_removed_from_both_stores(env):
    docs, store, index, _, sync = env
    f = docs / "a.txt"
    f.write_text("Warranty expires 2027-01-01")
    sync.sync()
    f.unlink()

    stats = sync.sync()

    assert stats.removed == 1
    assert index.list_all() == []
    assert store.list_doc_ids() == set()


def test_edited_file_replaces_old_version(env):
    docs, store, index, _, sync = env
    f = docs / "a.txt"
    f.write_text("Version one")
    sync.sync()
    old_id = index.list_all()[0].id

    f.write_text("Version two, edited")
    _touch_later(f)
    stats = sync.sync()

    assert stats.updated == 1 and stats.added == 0 and stats.removed == 0
    records = index.list_all()
    assert len(records) == 1 and records[0].id != old_id
    assert store.list_doc_ids() == {records[0].id}


def test_moved_file_updates_path_without_reembedding(env):
    docs, store, index, embedder, sync = env
    (docs / "a.txt").write_text("Insurance policy text")
    sync.sync()
    calls = embedder.calls

    (docs / "archive").mkdir()
    (docs / "a.txt").rename(docs / "archive" / "a.txt")
    stats = sync.sync()

    assert stats.moved == 1 and stats.added == 0 and stats.removed == 0
    assert embedder.calls == calls
    new_path = str((docs / "archive" / "a.txt").resolve())
    assert index.list_all()[0].path == new_path
    assert store.paths() == {new_path}


def test_missing_folder_keeps_its_documents(env, tmp_path):
    docs, store, index, _, sync = env
    (docs / "a.txt").write_text("Keep me")
    sync.sync()

    docs.rename(tmp_path / "unmounted")
    stats = sync.sync()

    assert stats.skipped_roots == [str(docs.resolve())]
    assert stats.removed == 0
    assert len(index.list_all()) == 1


def test_documents_outside_synced_folders_are_left_alone(env, tmp_path):
    docs, store, index, _, sync = env
    other = tmp_path / "other"
    other.mkdir()
    (other / "x.txt").write_text("Ingested by /api/ingest, not by sync")
    # Simulate a one-off /api/ingest of a folder that is not synced
    from ohara.sources.local import LocalFileSystemSource
    sync.ingestion.source = LocalFileSystemSource(str(other), [".txt"])
    sync.ingestion.run()

    stats = sync.sync()

    assert stats.removed == 0
    assert len(index.list_all()) == 1


def test_hidden_and_lock_files_are_ignored(env):
    docs, _, index, _, sync = env
    (docs / ".hidden.txt").write_text("hidden")
    (docs / "~$report.docx").write_bytes(b"lock")
    (docs / ".git").mkdir()
    (docs / ".git" / "notes.txt").write_text("git internals")
    (docs / "real.txt").write_text("real")

    stats = sync.sync()

    assert stats.added == 1
    assert index.list_all()[0].path.endswith("real.txt")


def test_duplicate_copies_index_once(env):
    docs, _, index, _, sync = env
    (docs / "a.txt").write_text("Same bytes")
    (docs / "b.txt").write_text("Same bytes")

    stats = sync.sync()
    assert stats.added == 1
    assert len(index.list_all()) == 1

    # Deleting one copy keeps the document, pointing at the surviving copy
    kept = index.list_all()[0].path
    Path(kept).unlink()
    stats = sync.sync()
    assert stats.removed == 0 and stats.moved == 1
    assert index.list_all()[0].path != kept


def test_crash_after_vectors_before_record_recovers(env):
    """Chunks written, SQLite record missing, file still present -> re-ingest on next pass."""
    docs, store, index, _, sync = env
    (docs / "a.txt").write_text("Crash test")
    sync.sync()
    doc_id = index.list_all()[0].id
    index.delete(doc_id)   # simulate the crash

    stats = sync.sync()
    assert stats.added == 1
    assert index.exists(doc_id)


def test_orphan_chunks_of_deleted_files_are_removed(env):
    docs, store, index, _, sync = env
    f = docs / "a.txt"
    f.write_text("Orphan test")
    sync.sync()
    index.delete(index.list_all()[0].id)   # crash left chunks without a record
    f.unlink()                             # and the file is gone

    stats = sync.sync()
    assert stats.orphans_removed == 1
    assert store.list_doc_ids() == set()


def test_rehash_ignores_cache(env):
    docs, _, index, _, sync = env
    f = docs / "a.txt"
    f.write_text("AAAA")
    sync.sync()
    st = f.stat()
    f.write_text("BBBB")                       # same size
    os.utime(f, (st.st_atime, st.st_mtime))    # and same mtime: cache can't see it

    assert sync.sync().updated == 0
    assert sync.sync(rehash=True).updated == 1
