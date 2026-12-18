from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections import Counter

from mimamsa.converters._utils import strip_fences
from mimamsa.models import HybridDocument

# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------

class Enricher(ABC):
    @abstractmethod
    def enrich(self, doc: HybridDocument) -> None:
        """Mutate doc.meta.metadata in-place. Must not raise."""


# ---------------------------------------------------------------------------
# DocCategoryEnricher
# ---------------------------------------------------------------------------

_CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "payslip":  ["payslip", "payroll", "salary", "earnings", "net pay", "gross pay",
                 "deduction", "pf ", "provident fund", "tax deducted", "tds"],
    "invoice":  ["invoice", "bill to", "due date", "amount due", "invoice number",
                 "gst", "tax invoice", "subtotal", "payment terms"],
    "receipt":  ["receipt", "thank you for your purchase", "total paid", "cash received",
                 "amount received", "payment received"],
    "contract": ["agreement", "whereas", "hereinafter", "terms and conditions",
                 "obligations", "party", "clause", "indemnif", "liability",
                 "effective date", "termination"],
    "report":   ["executive summary", "findings", "recommendations", "methodology",
                 "conclusion", "analysis", "figure", "table", "appendix"],
    "form":     ["please fill", "applicant", "date of birth", "signature", "checkbox",
                 "form no", "application form", "declaration"],
}


class DocCategoryEnricher(Enricher):
    def enrich(self, doc: HybridDocument) -> None:
        text = strip_fences(doc.full_content).lower()
        scores = {
            cat: sum(1 for kw in kws if kw in text)
            for cat, kws in _CATEGORY_KEYWORDS.items()
        }
        best_cat, best_score = max(scores.items(), key=lambda x: x[1])
        doc.meta.metadata["category"] = best_cat if best_score > 0 else "other"


# ---------------------------------------------------------------------------
# DateExtractor
# ---------------------------------------------------------------------------

# Ordered most-specific first to avoid partial matches shadowing full dates.
_DATE_PATTERNS: list[re.Pattern] = [
    # ISO: 2024-01-15
    re.compile(r"\b(\d{4}-\d{2}-\d{2})\b"),
    # Month DD, YYYY: January 15, 2024 / Jan 15, 2024
    re.compile(
        r"\b((?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?"
        r"|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
        r"[\s.]+\d{1,2},?\s+\d{4})\b",
        re.IGNORECASE,
    ),
    # DD/MM/YYYY or MM/DD/YYYY: 15/01/2024
    re.compile(r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{4})\b"),
    # DD Month YYYY: 15 January 2024
    re.compile(
        r"\b(\d{1,2}\s+(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?"
        r"|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
        r"\s+\d{4})\b",
        re.IGNORECASE,
    ),
]


class DateExtractor(Enricher):
    def enrich(self, doc: HybridDocument) -> None:
        text = strip_fences(doc.full_content)
        for pattern in _DATE_PATTERNS:
            m = pattern.search(text)
            if m:
                doc.meta.metadata["doc_date"] = m.group(1)
                return
        doc.meta.metadata["doc_date"] = None


# ---------------------------------------------------------------------------
# KeyPhraseEnricher
# ---------------------------------------------------------------------------

_STOPWORDS = frozenset(
    "the a an and or but in on at to of for with from is are was were be been "
    "being have has had do does did will would could should may might shall not "
    "no this that these those it its we our you your they their he she his her "
    "i me my also by as up if so than then there when where which who whom whose "
    "what how all any each more most some such into through during before after "
    "above below between into through out about".split()
)


class KeyPhraseEnricher(Enricher):
    def __init__(self, top_n: int = 5, min_len: int = 4) -> None:
        self.top_n = top_n
        self.min_len = min_len

    def enrich(self, doc: HybridDocument) -> None:
        text = strip_fences(doc.full_content).lower()
        words = re.findall(r"\b[a-z][a-z'-]{%d,}\b" % (self.min_len - 1), text)
        words = [w for w in words if w not in _STOPWORDS and not w.isdigit()]
        freq = Counter(words)
        doc.meta.metadata["key_phrases"] = [w for w, _ in freq.most_common(self.top_n)]


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class EnrichmentPipeline:
    """
    Runs a sequence of Enrichers against a HybridDocument after conversion
    and before chunking. Each enricher writes to doc.meta.metadata.
    Failures are silently swallowed — enrichment is best-effort.
    """

    def __init__(self, enrichers: list[Enricher]) -> None:
        self.enrichers = enrichers

    def run(self, doc: HybridDocument) -> None:
        for enricher in self.enrichers:
            try:
                enricher.enrich(doc)
            except Exception:
                pass


def default_enrichment_pipeline() -> EnrichmentPipeline:
    return EnrichmentPipeline([
        DocCategoryEnricher(),
        DateExtractor(),
        KeyPhraseEnricher(top_n=5),
    ])
