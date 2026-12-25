from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager

from ohara.models import Chunk


class SQLiteReadUnitStore:
    """
    Read units for "search small, read whole": the text the LLM reads when one of its
    search units is retrieved. Kept in the same SQLite file as the document records.

    The source path is not stored here: it is taken from the search unit's metadata at
    query time, which folder sync keeps current when a file moves.
    """

    _CREATE = """
        CREATE TABLE IF NOT EXISTS read_units (
            id        TEXT PRIMARY KEY,
            doc_id    TEXT NOT NULL,
            ord       INTEGER NOT NULL,
            text      TEXT NOT NULL,
            metadata  TEXT NOT NULL
        )
    """

    def __init__(self, db_path: str = "./data/ohara.db") -> None:
        self.db_path = db_path
        with self._conn() as conn:
            conn.execute(self._CREATE)
            conn.execute("CREATE INDEX IF NOT EXISTS read_units_doc ON read_units (doc_id)")

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def replace(self, doc_id: str, units: list[Chunk]) -> None:
        """Replace every read unit of one document, atomically."""
        with self._conn() as conn:
            conn.execute("DELETE FROM read_units WHERE doc_id = ?", (doc_id,))
            conn.executemany(
                "INSERT INTO read_units (id, doc_id, ord, text, metadata) VALUES (?, ?, ?, ?, ?)",
                [
                    (u.id, doc_id, u.metadata.get("chunk_index", i), u.text,
                     json.dumps({k: v for k, v in u.metadata.items() if k != "source_path"}))
                    for i, u in enumerate(units)
                ],
            )

    def get_many(self, ids: list[str]) -> dict[str, Chunk]:
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        with self._conn() as conn:
            rows = conn.execute(
                f"SELECT id, doc_id, text, metadata FROM read_units WHERE id IN ({marks})", ids
            ).fetchall()
        out = {}
        for id_, doc_id, text, meta in rows:
            metadata = json.loads(meta)
            out[id_] = Chunk(id=id_, doc_id=doc_id, text=text, metadata=metadata,
                             chunk_type=metadata.get("chunk_type", "page"))
        return out

    def delete(self, doc_id: str) -> None:
        with self._conn() as conn:
            conn.execute("DELETE FROM read_units WHERE doc_id = ?", (doc_id,))

    def list_doc_ids(self) -> set[str]:
        with self._conn() as conn:
            return {r[0] for r in conn.execute("SELECT DISTINCT doc_id FROM read_units")}
