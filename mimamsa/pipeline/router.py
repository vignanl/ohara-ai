import re
from typing import Literal

QueryType = Literal["conversational", "lookup", "summary"]

# Stems matched at word boundaries only — "summariz" matches summarize/summarizing
# but NOT a word that contains "summariz" in the middle.
SUMMARY_STEMS = {
    "summariz",   # summarize, summarizing, summarization
    "describ",    # describe, describing, description
    "highlight",  # highlight, highlights, highlighting
    "outline",    # outline, outlining
    "recap",      # recap, recapping
    "breakdown",  # breakdown
}

# Multi-word phrases specific enough to not misfire as substrings.
SUMMARY_PHRASES = {
    "tell me about",
    "main points", "key points",
    "generate a table", "table of",
    "list all", "list every",
    "across all", "across the",
    "break down",
    "last few months", "last 6", "last six", "last 3", "last three",
    "last 12", "last twelve",
}

# Single words matched as whole words only (not substrings).
SUMMARY_WORDS = {"summary", "overview", "recap"}

# Multi-word phrases checked via startswith — single-word greetings ("hello", "hi",
# "thanks", "bye", "help") are already caught by the ≤ 2-word count check below.
CONVERSATIONAL_STARTS = {
    "how are you",
    "what can you do",
    "thank you",
    "good morning",
    "good evening",
}


def _stem_match(query: str, stems: set[str]) -> bool:
    """True if any word in the query starts with one of the stems."""
    return any(re.search(r'\b' + re.escape(s), query) for s in stems)


def _word_match(query: str, words: set[str]) -> bool:
    """True if any of the words appear as a whole word in the query."""
    return any(re.search(r'\b' + re.escape(w) + r'\b', query) for w in words)


def classify(query: str) -> QueryType:
    q = query.lower().strip()
    words = q.split()

    if len(words) <= 2 or any(q.startswith(s) for s in CONVERSATIONAL_STARTS):
        return "conversational"
    if _stem_match(q, SUMMARY_STEMS):
        return "summary"
    if _word_match(q, SUMMARY_WORDS):
        return "summary"
    if any(phrase in q for phrase in SUMMARY_PHRASES):
        return "summary"
    return "lookup"
