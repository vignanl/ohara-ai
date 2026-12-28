"""
Does a generated answer give the right value? Checked without a model, as a second opinion
on the LLM judge.

    "hit"      the gold value is there and no competing value is
    "miss"     the gold value is not there
    "unclear"  code can't tell: the gold value appears next to another value of the same kind
               ("Rs. 28,450 plus GST, so Rs. 33,571"), after a "not", or only partly

Values are compared by meaning, not spelling: Rs. 10,00,000 = ₹10,00,000 = 10 lakh, and
25-Apr-2024 = April 25, 2024. "unclear" is reported as such, never counted as right or wrong.
"""
from __future__ import annotations

import re
from decimal import Decimal
from typing import Iterable

from evals.metrics import alnum, find_needle

_MONTHS = {m: i for i, m in enumerate(
    ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), 1)}
_MON = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_SEP = r"[\s\-/,]*"
_DATES = [
    (re.compile(rf"\b(?P<d>\d{{1,2}})(?:st|nd|rd|th)?(?:\s+of)?{_SEP}(?P<m>{_MON}){_SEP}(?P<y>\d{{4}}|\d{{2}})\b", re.I)),
    (re.compile(rf"\b(?P<m>{_MON}){_SEP}(?P<d>\d{{1,2}})(?:st|nd|rd|th)?{_SEP}(?P<y>\d{{4}})\b", re.I)),
    (re.compile(r"\b(?P<y>\d{4})-(?P<m>\d{1,2})-(?P<d>\d{1,2})\b")),
    (re.compile(r"\b(?P<d>\d{1,2})[-/.](?P<m>\d{1,2})[-/.](?P<y>\d{4})\b")),   # Indian order
]
_SCALE = {"thousand": 10**3, "lakh": 10**5, "lakhs": 10**5, "lac": 10**5, "lacs": 10**5,
          "million": 10**6, "crore": 10**7, "crores": 10**7}
_NUMBER = re.compile(
    r"(?P<cur>₹)?"
    r"(?<![A-Za-z0-9.,])(?<![A-Za-z0-9][-/])(?P<n>\d[\d,]*(?:\.\d+)?)"
    r"(?:\s*(?P<scale>thousand|lakhs?|lacs?|million|crores?)\b)?"
    r"(?!\d)(?![-/][A-Za-z0-9])(?!(?!kwh|units?|rs|rupees)[A-Za-z])", re.I)
_VALUE_NEEDLE = re.compile(r"(?:₹|Rs\.?|INR)?\s*[\d,]+(?:\.\d+)?\s*(?:units?|kwh)?", re.I)
_NEGATION = re.compile(r"\b(?:not|never|isn't|wasn't|cannot|incorrect|wrong)\b", re.I)


# "tax_itr2_priya_2324.pdf" cited as a source is not a 2,324
_FILE_NAME = re.compile(r"[^\s\[\](),`'\"]+\.(?:pdf|xlsx|docx|pptx|csv|txt|md)\b", re.I)


def _rupees(text: str) -> str:
    return re.sub(r"(?:₹|\bRs\.?|\bINR)\s*(?=\d)", "₹", text, flags=re.I)


def dates(text: str) -> tuple[list[tuple[int, int, int]], str]:
    """All full dates as (year, month, day), and the text with them blanked out."""
    found = []
    for pattern in _DATES:
        def take(m: re.Match) -> str:
            mon = m["m"].lower()
            month = int(mon) if mon.isdigit() else _MONTHS[mon[:3]]
            year = int(m["y"]) + (2000 if len(m["y"]) == 2 else 0)
            found.append((year, month, int(m["d"])))
            return " " * len(m[0])
        text = pattern.sub(take, text)
    return found, text


def numbers(text: str) -> list[tuple[Decimal, bool, int]]:
    """(value, looks like an amount, position). Dates and numbers inside IDs are not included."""
    out = []
    for m in _NUMBER.finditer(dates(text)[1]):
        raw = m["n"].rstrip(",")
        value = Decimal(raw.replace(",", ""))
        plain_year = raw.isdigit() and len(raw) == 4 and 1900 <= value <= 2100
        amount = bool(m["cur"] or m["scale"] or "," in raw or "." in raw
                      or (value >= 100 and not plain_year))
        out.append((value * _SCALE.get((m["scale"] or "").lower(), 1), amount, m.start("n")))
    return out


def _negated(text: str, pos: int) -> bool:
    """Is there a "not" earlier in the same sentence?"""
    start = max((m.end() for m in re.finditer(r"[.!?]\s+(?=[A-Z])|\n", text[:pos])), default=0)
    return bool(_NEGATION.search(text[start:pos]))


def _shape(token: str) -> str:
    return re.sub(r"[A-Za-z]", "A", re.sub(r"\d", "9", token))


def _tokens(text: str) -> list[str]:
    return [t for t in (re.sub(r"^\W+|\W+$", "", t) for t in text.split()) if t]


def check_value(answer: str, needles: Iterable[str], question: str = "") -> str:
    needles = list(needles)
    answer = _FILE_NAME.sub(" ", answer)

    # An amount or a count
    for n in needles:
        digits = re.sub(r"\D", "", n)
        if _VALUE_NEEDLE.fullmatch(n.strip()) and len(digits) < 10:
            answer = _rupees(answer)
            gold = numbers(_rupees(n))[0][0]
            given = numbers(answer)
            at = [pos for v, _, pos in given if v == gold]
            if not at:
                return "miss"
            asked = {v for v, _, _ in numbers(_rupees(question))}
            others = [v for v, amount, _ in given if amount and v != gold and v not in asked]
            return "unclear" if others or any(_negated(answer, p) for p in at) else "hit"

    # A date, or a period with two dates
    for n in needles:
        gold_dates = set(dates(n)[0])
        if gold_dates:
            given_dates = set(dates(answer)[0])
            if gold_dates <= given_dates:
                return "unclear" if given_dates > gold_dates or _NEGATION.search(answer) else "hit"
            low = answer.lower()
            names = list(_MONTHS)
            # "due on 25 April", or "1 to 31 March 2024": not a full date, not a wrong one either
            partly = given_dates <= gold_dates and all(re.search(rf"\b0?{d}(?:st|nd|rd|th)?\b", low) and names[m - 1] in low
                         for _, m, d in gold_dates)
            return "unclear" if partly else "miss"

    # An ID (one token), or words
    hit = find_needle(answer, needles)
    ids = [n for n in needles if len(n.split()) == 1]
    if hit is not None:
        gold_ids = {alnum(n) for n in ids}
        shapes = {_shape(n) for n in ids}
        others = [t for t in _tokens(answer) if _shape(t) in shapes and alnum(t) not in gold_ids]
        return "unclear" if others or _negated(answer, hit[0]) else "hit"
    if ids:
        return "miss"
    words = {w for n in needles for w in re.findall(r"[a-z]{4,}", n.lower())}
    return "unclear" if words & set(re.findall(r"[a-z]{4,}", answer.lower())) else "miss"
