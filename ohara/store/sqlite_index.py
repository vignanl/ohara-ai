from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime


@dataclass
class DocRecord:
    id: str
    path: str
    source: str
    mime_type: str
    has_tables: bool
    tier: str           # "T1" | "T2" | "T3"
    page_count: int
    prose_token_count: int
    indexed_at: datetime
    category: str | None = None       # enrichment: payslip/invoice/contract/…
    doc_date: str | None = None       # enrichment: first date found in doc
    key_phrases: str | None = None    # enrichment: CSV of top key phrases
    size_bytes: int | None = None     # file size at index time (folder sync change detection)
    modified_at: datetime | None = None  # file mtime at index time


class SQLiteDocIndex:
    """
    Lightweight document registry tracking tier assignment and table presence.
    Separate from ChromaDB — stores document-level facts, not chunk vectors.
    """

    _CREATE = """
        CREATE TABLE IF NOT EXISTS documents (
            id                TEXT PRIMARY KEY,
            path              TEXT NOT NULL,
            source            TEXT NOT NULL,
            mime_type         TEXT NOT NULL,
            has_tables        INTEGER NOT NULL DEFAULT 0,
            tier              TEXT NOT NULL DEFAULT 'T1',
            page_count        INTEGER NOT NULL DEFAULT 0,
            prose_token_count INTEGER NOT NULL DEFAULT 0,
            indexed_at        TEXT NOT NULL,
            category          TEXT,
            doc_date          TEXT,
            key_phrases       TEXT,
            size_bytes        INTEGER,
            modified_at       TEXT
        )
    """

    # Columns added after initial schema — run on every startup to handle existing DBs
    _MIGRATIONS = [
        ("category",    "TEXT"),
        ("doc_date",    "TEXT"),
        ("key_phrases", "TEXT"),
        ("size_bytes",  "INTEGER"),
        ("modified_at", "TEXT"),
    ]

    def __init__(self, db_path: str = "./data/ohara.db") -> None:
        self.db_path = db_path
        with self._conn() as conn:
            conn.execute(self._CREATE)
            self._migrate(conn)

    @staticmethod
    def _migrate(conn: sqlite3.Connection) -> None:
        existing = {row[1] for row in conn.execute("PRAGMA table_info(documents)").fetchall()}
        for col, defn in SQLiteDocIndex._MIGRATIONS:
            if col not in existing:
                conn.execute(f"ALTER TABLE documents ADD COLUMN {col} {defn}")

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def upsert(self, record: DocRecord) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO documents
                    (id, path, source, mime_type, has_tables, tier,
                     page_count, prose_token_count, indexed_at,
                     category, doc_date, key_phrases, size_bytes, modified_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.path,
                    record.source,
                    record.mime_type,
                    int(record.has_tables),
                    record.tier,
                    record.page_count,
                    record.prose_token_count,
                    record.indexed_at.isoformat(),
                    record.category,
                    record.doc_date,
                    record.key_phrases,
                    record.size_bytes,
                    record.modified_at.isoformat() if record.modified_at else None,
                ),
            )

    def get(self, doc_id: str) -> DocRecord | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE id = ?", (doc_id,)
            ).fetchone()
        if row is None:
            return None
        return self._row_to_record(row)

    def exists(self, doc_id: str) -> bool:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT 1 FROM documents WHERE id = ?", (doc_id,)
            ).fetchone()
        return row is not None

    def delete(self, doc_id: str) -> None:
        with self._conn() as conn:
            conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))

    def list_all(self) -> list[DocRecord]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM documents").fetchall()
        return [self._row_to_record(r) for r in rows]

    def update_location(
        self, doc_id: str, path: str, size_bytes: int, modified_at: datetime
    ) -> None:
        """Record a move/rename/touch of an already-indexed file (content unchanged)."""
        with self._conn() as conn:
            conn.execute(
                "UPDATE documents SET path = ?, size_bytes = ?, modified_at = ? WHERE id = ?",
                (path, size_bytes, modified_at.isoformat(), doc_id),
            )

    def list_with_tables(self) -> list[DocRecord]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE has_tables = 1"
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def list_by_tier(self, tier: str) -> list[DocRecord]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE tier = ?", (tier,)
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> DocRecord:
        return DocRecord(
            id=row["id"],
            path=row["path"],
            source=row["source"],
            mime_type=row["mime_type"],
            has_tables=bool(row["has_tables"]),
            tier=row["tier"],
            page_count=row["page_count"],
            prose_token_count=row["prose_token_count"],
            indexed_at=datetime.fromisoformat(row["indexed_at"]),
            category=row["category"],
            doc_date=row["doc_date"],
            key_phrases=row["key_phrases"],
            size_bytes=row["size_bytes"],
            modified_at=(
                datetime.fromisoformat(row["modified_at"]) if row["modified_at"] else None
            ),
        )

    def list_by_category(self, category: str) -> list[DocRecord]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE category = ?", (category,)
            ).fetchall()
        return [self._row_to_record(r) for r in rows]
