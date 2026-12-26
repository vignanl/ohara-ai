from __future__ import annotations

import json
import re
import sqlite3
from contextlib import contextmanager

from ohara.models import Chunk

# Question words that say nothing about the document. BM25 gives rare words high weight, and
# in a small collection of bills and tables even "what" or "my" can be rare.
_STOPWORDS = frozenset("""
    a about am an and any are as at be been by can could did do does for from had has have how
    i if in into is it its me my of on or our please shall should show so tell than that the
    their them then there these they this those to us was we were what when where which who
    whom whose why will with would you your
""".split())


def keyword_query(question: str) -> str:
    """An FTS5 query matching any meaningful word of the question; "" if there is none."""
    words = dict.fromkeys(re.findall(r"[^\W_]+", question.lower()))
    return " OR ".join(f'"{w}"' for w in words if w not in _STOPWORDS)


class SQLiteReadUnitStore:
    """
    Read units for "search small, read whole": the text the LLM reads when one of its
    search units is retrieved. Kept in the same SQLite file as the document records.

    The source path is not stored here: it is taken from the search unit's metadata at
    query time, which folder sync keeps current when a file moves.

    The text of the search units is kept here too, in a full-text index for keyword (BM25)
    search. It is written and deleted together with the read units.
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
            conn.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS search_units_fts USING fts5"
                "(id UNINDEXED, doc_id UNINDEXED, text, tokenize = 'porter unicode61')"
            )

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def replace(self, doc_id: str, units: list[Chunk], search_units: list[Chunk] = ()) -> None:
        """Replace every read unit of one document and its keyword index, atomically."""
        with self._conn() as conn:
            conn.execute("DELETE FROM read_units WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM search_units_fts WHERE doc_id = ?", (doc_id,))
            conn.executemany(
                "INSERT INTO search_units_fts (id, doc_id, text) VALUES (?, ?, ?)",
                [(s.id, doc_id, s.text) for s in search_units],
            )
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

    def keyword_search(self, question: str, top_k: int) -> list[str]:
        """Ids of the search units that best match the question's words, by BM25."""
        match = keyword_query(question)
        if not match or top_k <= 0:
            return []
        with self._conn() as conn:
            return [r[0] for r in conn.execute(
                "SELECT id FROM search_units_fts WHERE search_units_fts MATCH ? "
                "ORDER BY bm25(search_units_fts), rowid LIMIT ?", (match, top_k)
            )]

    def delete(self, doc_id: str) -> None:
        with self._conn() as conn:
            conn.execute("DELETE FROM read_units WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM search_units_fts WHERE doc_id = ?", (doc_id,))

    def list_doc_ids(self) -> set[str]:
        with self._conn() as conn:
            return {r[0] for r in conn.execute("SELECT DISTINCT doc_id FROM read_units")}
