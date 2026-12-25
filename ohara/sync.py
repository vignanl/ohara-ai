"""
Folder sync: keep the index in step with document folders on disk.

Ohara owns no copy of your files. You point it at folders (OHARA_DOCS_DIRS) and each
sync pass reconciles the index with what is on disk:

    new file            -> ingest
    edited file         -> ingest new content, remove the old version
    moved/renamed file  -> same sha256, so only the stored path changes (no re-embedding)
    deleted file        -> remove its chunks and its record

Safety rules:
    - A configured folder that is missing (unmounted drive, typo) is skipped, and the
      documents indexed from it are kept. Nothing is deleted because a folder vanished.
    - A file that exists but cannot be read is treated as present, not deleted.
    - Deletes remove vectors first, then the SQLite record. A crash in between leaves a
      record whose file is gone, and the next pass retries the delete. Search never
      returns chunks of a deleted document.
    - Chunks with no SQLite record (crash between the two writes of an ingest, for a
      file that has since disappeared) are removed as orphans.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from ohara.models import DocumentMeta, RawDocument
from ohara.pipeline.ingest import IngestionPipeline
from ohara.sources.local import LocalFileSystemSource

logger = logging.getLogger(__name__)

# One writer at a time: sync passes and /api/ingest share this lock.
write_lock = threading.Lock()


@dataclass
class SyncStats:
    added: int = 0
    updated: int = 0        # same path, new content
    moved: int = 0          # same content, new path (or touched: new mtime)
    removed: int = 0
    unchanged: int = 0
    orphans_removed: int = 0
    skipped_roots: list[str] = field(default_factory=list)
    errors: list[tuple[str, str]] = field(default_factory=list)
    started_at: datetime | None = None
    finished_at: datetime | None = None

    def as_dict(self) -> dict:
        return {
            "added": self.added,
            "updated": self.updated,
            "moved": self.moved,
            "removed": self.removed,
            "unchanged": self.unchanged,
            "orphans_removed": self.orphans_removed,
            "skipped_roots": self.skipped_roots,
            "errors": [{"path": p, "error": e} for p, e in self.errors],
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
        }


def _is_under(path: str, root: Path) -> bool:
    try:
        Path(path).relative_to(root)
        return True
    except ValueError:
        return False


class FolderSync:
    def __init__(
        self,
        roots: list[str],
        extensions: list[str],
        ingestion: IngestionPipeline,
    ):
        if ingestion.doc_index is None:
            raise ValueError("FolderSync needs an IngestionPipeline with a doc_index")
        self.roots = [Path(r).expanduser().resolve() for r in roots]
        self.extensions = extensions
        self.ingestion = ingestion
        self.store = ingestion.store
        self.doc_index = ingestion.doc_index
        self.last_stats: SyncStats | None = None
        self.running = False

    def sync(self, rehash: bool = False) -> SyncStats:
        """Run one reconcile pass. rehash=True ignores the size/mtime cache and re-reads every file."""
        with write_lock:
            self.running = True
            try:
                stats = self._sync(rehash)
            finally:
                self.running = False
        self.last_stats = stats
        return stats

    def _sync(self, rehash: bool) -> SyncStats:
        stats = SyncStats(started_at=datetime.now(timezone.utc))
        records = self.doc_index.list_all()
        by_id = {r.id: r for r in records}
        known = {} if rehash else {
            r.path: (r.size_bytes, r.modified_at, r.id) for r in records if r.size_bytes is not None
        }

        # 1. Scan every reachable root. doc_id -> all paths holding that content.
        on_disk: dict[str, list[DocumentMeta]] = {}
        scanned_roots: list[Path] = []
        unreadable: set[str] = set()
        for root in self.roots:
            if not root.is_dir():
                logger.warning("Docs folder not found, skipping (its documents are kept): %s", root)
                stats.skipped_roots.append(str(root))
                continue
            source = LocalFileSystemSource(str(root), self.extensions, known=known)
            for meta in source.list_documents():
                on_disk.setdefault(meta.id, []).append(meta)
            unreadable |= source.failed_paths
            for p in source.failed_paths:
                stats.errors.append((p, "Could not read file"))
            scanned_roots.append(root)

        # 2. Present on disk: ingest new content, record moves.
        added_paths: set[str] = set()
        for doc_id, metas in on_disk.items():
            rec = by_id.get(doc_id)
            # Identical copies in several places: keep the recorded path if it still exists
            meta = next((m for m in metas if rec and m.path == rec.path), metas[0])
            if rec is None:
                error = self._ingest(meta)
                if error is None:
                    stats.added += 1
                    added_paths.add(meta.path)
                else:
                    stats.errors.append((meta.path, error))
            elif (rec.path, rec.size_bytes, rec.modified_at) != (meta.path, meta.size_bytes, meta.modified_at):
                self.doc_index.update_location(doc_id, meta.path, meta.size_bytes, meta.modified_at)
                if rec.path != meta.path:
                    self.store.update_doc_metadata(doc_id, {"path": meta.path, "source_path": meta.path})
                stats.moved += 1
            else:
                stats.unchanged += 1

        # 3. Indexed from a scanned root but gone from disk: delete.
        for rec in records:
            if rec.id in on_disk or rec.source != "local" or rec.path in unreadable:
                continue
            if not any(_is_under(rec.path, root) for root in scanned_roots):
                continue   # outside our folders, or its folder is currently missing
            self._delete(rec.id)
            if rec.path in added_paths:
                stats.updated += 1   # same path, new content: an edit, not add + remove
                stats.added -= 1
            else:
                stats.removed += 1

        # 4. Orphan chunks: in the vector store with no SQLite record and no file.
        recorded = {r.id for r in self.doc_index.list_all()}
        for doc_id in self.store.list_doc_ids() - recorded:
            if doc_id not in on_disk:
                self.store.delete(doc_id)
                stats.orphans_removed += 1
        read_units = self.ingestion.read_units
        if read_units is not None:
            for doc_id in read_units.list_doc_ids() - recorded:
                if doc_id not in on_disk:
                    read_units.delete(doc_id)

        stats.finished_at = datetime.now(timezone.utc)
        logger.info("Folder sync: %s", {k: v for k, v in stats.as_dict().items() if v and k != "errors"})
        return stats

    def _ingest(self, meta: DocumentMeta) -> str | None:
        try:
            raw = RawDocument(meta=meta, content=Path(meta.path).read_bytes())
        except OSError as e:
            return f"Could not read file: {e}"
        return self.ingestion.ingest_one(meta, raw=raw)

    def _delete(self, doc_id: str) -> None:
        self.store.delete(doc_id)          # vectors first: search stops returning it
        if self.ingestion.read_units is not None:
            self.ingestion.read_units.delete(doc_id)
        self.doc_index.delete(doc_id)      # then the record
