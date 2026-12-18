"""Tests for SQLiteDocIndex — enrichment fields, migration, filtering."""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

import pytest

from mimamsa.store.sqlite_index import DocRecord, SQLiteDocIndex


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _record(**kwargs) -> DocRecord:
    defaults = dict(
        id="doc-1",
        path="/docs/test.pdf",
        source="local",
        mime_type="application/pdf",
        has_tables=False,
        tier="T1",
        page_count=1,
        prose_token_count=500,
        indexed_at=_now(),
        category=None,
        doc_date=None,
        key_phrases=None,
    )
    defaults.update(kwargs)
    return DocRecord(**defaults)


# ---------------------------------------------------------------------------
# Basic CRUD
# ---------------------------------------------------------------------------

class TestSQLiteDocIndexCRUD:
    def test_upsert_and_get(self, tmp_path):
        idx = SQLiteDocIndex(str(tmp_path / "db.sqlite"))
        rec = _record()
        idx.upsert(rec)
        got = idx.get("doc-1")
        assert got is not None
        assert got.id == "doc-1"
        assert got.path == "/docs/test.pdf"

    def test_exists(self, tmp_path):
        idx = SQLiteDocIndex(str(tmp_path / "db.sqlite"))
        assert not idx.exists("doc-1")
        idx.upsert(_record())
        assert idx.exists("doc-1")

    def test_delete(self, tmp_path):
        idx = SQLiteDocIndex(str(tmp_path / "db.sqlite"))
        idx.upsert(_record())
        idx.delete("doc-1")
        assert not idx.exists("doc-1")

    def test_get_missing_returns_none(self, tmp_path):
        idx = SQLiteDocIndex(str(tmp_path / "db.sqlite"))
        assert idx.get("nope") is None


# ---------------------------------------------------------------------------
# Enrichment fields roundtrip
# ---------------------------------------------------------------------------

class TestEnrichmentFields:
    def test_category_stored_and_retrieved(self, tmp_path):
        idx = SQLiteDocIndex(str(tmp_path / "db.sqlite"))
        idx.upsert(_record(category="payslip"))
        assert idx.get("doc-1").category == "payslip"

    def test_doc_date_stored_and_retrieved(self, tmp_path):
        idx = SQLiteDocIndex(str(tmp_path / "db.sqlite"))
        idx.upsert(_record(doc_date="2024-03-15"))
        assert idx.get("doc-1").doc_date == "2024-03-15"

    def test_key_phrases_stored_and_retrieved(self, tmp_path):
        idx = SQLiteDocIndex(str(tmp_path / "db.sqlite"))
        idx.upsert(_record(key_phrases="salary, tax, deduction"))
        assert idx.get("doc-1").key_phrases == "salary, tax, deduction"

    def test_null_enrichment_fields_default_to_none(self, tmp_path):
        idx = SQLiteDocIndex(str(tmp_path / "db.sqlite"))
        idx.upsert(_record())
        got = idx.get("doc-1")
        assert got.category is None
        assert got.doc_date is None
        assert got.key_phrases is None

    def test_upsert_overwrites_enrichment_fields(self, tmp_path):
        idx = SQLiteDocIndex(str(tmp_path / "db.sqlite"))
        idx.upsert(_record(category="invoice"))
        idx.upsert(_record(category="payslip"))
        assert idx.get("doc-1").category == "payslip"


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------

class TestFilteringByCategory:
    def test_list_by_category_returns_matches(self, tmp_path):
        idx = SQLiteDocIndex(str(tmp_path / "db.sqlite"))
        idx.upsert(_record(id="d1", category="payslip"))
        idx.upsert(_record(id="d2", category="invoice"))
        idx.upsert(_record(id="d3", category="payslip"))
        result = idx.list_by_category("payslip")
        ids = {r.id for r in result}
        assert ids == {"d1", "d3"}

    def test_list_by_category_empty_when_no_match(self, tmp_path):
        idx = SQLiteDocIndex(str(tmp_path / "db.sqlite"))
        idx.upsert(_record(id="d1", category="invoice"))
        assert idx.list_by_category("payslip") == []

    def test_list_with_tables_unaffected(self, tmp_path):
        idx = SQLiteDocIndex(str(tmp_path / "db.sqlite"))
        idx.upsert(_record(id="d1", has_tables=True, category="payslip"))
        idx.upsert(_record(id="d2", has_tables=False, category="invoice"))
        result = idx.list_with_tables()
        assert len(result) == 1 and result[0].id == "d1"


# ---------------------------------------------------------------------------
# Migration: existing DB without enrichment columns gets them added
# ---------------------------------------------------------------------------

class TestMigration:
    def test_migration_adds_columns_to_existing_db(self, tmp_path):
        db_path = str(tmp_path / "legacy.sqlite")

        # Create a DB with the old schema (no enrichment columns)
        conn = sqlite3.connect(db_path)
        conn.execute("""
            CREATE TABLE documents (
                id TEXT PRIMARY KEY, path TEXT NOT NULL, source TEXT NOT NULL,
                mime_type TEXT NOT NULL, has_tables INTEGER NOT NULL DEFAULT 0,
                tier TEXT NOT NULL DEFAULT 'T1', page_count INTEGER NOT NULL DEFAULT 0,
                prose_token_count INTEGER NOT NULL DEFAULT 0, indexed_at TEXT NOT NULL
            )
        """)
        conn.execute(
            "INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?)",
            ("old-doc", "/old.pdf", "local", "application/pdf", 0, "T1", 1, 100, "2024-01-01T00:00:00"),
        )
        conn.commit()
        conn.close()

        # Opening with SQLiteDocIndex should migrate automatically
        idx = SQLiteDocIndex(db_path)
        rec = idx.get("old-doc")
        assert rec is not None
        assert rec.category is None  # new column defaults to NULL

    def test_migration_idempotent(self, tmp_path):
        db_path = str(tmp_path / "db.sqlite")
        # Opening twice should not raise
        SQLiteDocIndex(db_path)
        SQLiteDocIndex(db_path)
