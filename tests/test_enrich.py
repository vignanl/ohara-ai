"""Tests for M2 EnrichmentPipeline enrichers."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from mimamsa.models import DocumentMeta, HybridDocument, HybridPage
from mimamsa.pipeline.enrich import (
    DateExtractor,
    DocCategoryEnricher,
    EnrichmentPipeline,
    KeyPhraseEnricher,
    default_enrichment_pipeline,
)


def _doc(text: str) -> HybridDocument:
    meta = DocumentMeta(
        id="test-id", source="local", path="/tmp/test.pdf",
        mime_type="application/pdf",
        modified_at=datetime.now(timezone.utc), size_bytes=100,
    )
    page = HybridPage(page_number=1, content=text, has_tables=False)
    return HybridDocument(meta=meta, pages=[page])


# ---------------------------------------------------------------------------
# DocCategoryEnricher
# ---------------------------------------------------------------------------

class TestDocCategoryEnricher:
    def test_payslip_detected(self):
        doc = _doc("Monthly payslip. Net pay: 5000. Gross pay: 6000. Deduction: 1000.")
        DocCategoryEnricher().enrich(doc)
        assert doc.meta.metadata["category"] == "payslip"

    def test_invoice_detected(self):
        doc = _doc("Invoice number: 1234. Bill to: Acme Corp. Amount due: $500. GST included.")
        DocCategoryEnricher().enrich(doc)
        assert doc.meta.metadata["category"] == "invoice"

    def test_contract_detected(self):
        doc = _doc("This agreement is entered into. Whereas the party agrees to the terms and conditions "
                   "hereinafter referred to. Indemnification clause applies.")
        DocCategoryEnricher().enrich(doc)
        assert doc.meta.metadata["category"] == "contract"

    def test_receipt_detected(self):
        doc = _doc("Receipt. Thank you for your purchase. Amount received: $100. Total paid: $100.")
        DocCategoryEnricher().enrich(doc)
        assert doc.meta.metadata["category"] == "receipt"

    def test_report_detected(self):
        doc = _doc("Executive summary. Findings indicate growth. Recommendations follow. "
                   "See appendix for methodology.")
        DocCategoryEnricher().enrich(doc)
        assert doc.meta.metadata["category"] == "report"

    def test_other_when_no_keywords_match(self):
        doc = _doc("The quick brown fox jumps over the lazy dog.")
        DocCategoryEnricher().enrich(doc)
        assert doc.meta.metadata["category"] == "other"

    def test_does_not_raise_on_empty_doc(self):
        doc = _doc("")
        DocCategoryEnricher().enrich(doc)
        assert "category" in doc.meta.metadata


# ---------------------------------------------------------------------------
# DateExtractor
# ---------------------------------------------------------------------------

class TestDateExtractor:
    def test_iso_date(self):
        doc = _doc("Report prepared on 2024-03-15.")
        DateExtractor().enrich(doc)
        assert doc.meta.metadata["doc_date"] == "2024-03-15"

    def test_slash_date(self):
        doc = _doc("Invoice date: 15/01/2024")
        DateExtractor().enrich(doc)
        assert doc.meta.metadata["doc_date"] == "15/01/2024"

    def test_long_month_name(self):
        doc = _doc("Effective January 15, 2024.")
        DateExtractor().enrich(doc)
        assert "January 15, 2024" in doc.meta.metadata["doc_date"]

    def test_abbreviated_month(self):
        doc = _doc("Date: Jan 5, 2023")
        DateExtractor().enrich(doc)
        assert doc.meta.metadata["doc_date"] is not None

    def test_no_date_returns_none(self):
        doc = _doc("No dates in this document whatsoever.")
        DateExtractor().enrich(doc)
        assert doc.meta.metadata["doc_date"] is None

    def test_prefers_iso_format(self):
        # ISO pattern is checked first
        doc = _doc("Created 2024-06-01. Also see March 2024 report.")
        DateExtractor().enrich(doc)
        assert doc.meta.metadata["doc_date"] == "2024-06-01"


# ---------------------------------------------------------------------------
# KeyPhraseEnricher
# ---------------------------------------------------------------------------

class TestKeyPhraseEnricher:
    def test_returns_list(self):
        doc = _doc("insurance policy coverage premium deductible insurance premium coverage policy")
        KeyPhraseEnricher(top_n=3).enrich(doc)
        phrases = doc.meta.metadata["key_phrases"]
        assert isinstance(phrases, list)
        assert len(phrases) <= 3

    def test_most_frequent_words_included(self):
        doc = _doc("salary salary salary tax tax payslip")
        KeyPhraseEnricher(top_n=2).enrich(doc)
        phrases = doc.meta.metadata["key_phrases"]
        assert "salary" in phrases

    def test_stopwords_excluded(self):
        doc = _doc("the and this that with from salary premium")
        KeyPhraseEnricher().enrich(doc)
        phrases = doc.meta.metadata["key_phrases"]
        for sw in ("the", "and", "this", "that", "with", "from"):
            assert sw not in phrases

    def test_short_words_excluded(self):
        doc = _doc("big tax fee due salary premium")
        KeyPhraseEnricher(min_len=5).enrich(doc)
        phrases = doc.meta.metadata["key_phrases"]
        for w in ("big", "tax", "fee", "due"):
            assert w not in phrases

    def test_empty_doc(self):
        doc = _doc("")
        KeyPhraseEnricher().enrich(doc)
        assert doc.meta.metadata["key_phrases"] == []


# ---------------------------------------------------------------------------
# EnrichmentPipeline
# ---------------------------------------------------------------------------

class TestEnrichmentPipeline:
    def test_runs_all_enrichers(self):
        called = []

        class TrackingEnricher:
            def enrich(self, doc):
                called.append(self)

        e1, e2 = TrackingEnricher(), TrackingEnricher()
        pipeline = EnrichmentPipeline([e1, e2])
        pipeline.run(_doc("test"))
        assert e1 in called and e2 in called

    def test_swallows_enricher_exceptions(self):
        class BrokenEnricher:
            def enrich(self, doc):
                raise RuntimeError("boom")

        pipeline = EnrichmentPipeline([BrokenEnricher()])
        pipeline.run(_doc("test"))  # must not raise

    def test_default_pipeline_sets_expected_keys(self):
        doc = _doc("Monthly payslip. Net pay 5000. Date 2024-01-15. salary salary salary.")
        default_enrichment_pipeline().run(doc)
        assert "category" in doc.meta.metadata
        assert "doc_date" in doc.meta.metadata
        assert "key_phrases" in doc.meta.metadata
