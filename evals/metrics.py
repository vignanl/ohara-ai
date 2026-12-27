"""
Retrieval metrics that are fair across chunking strategies.

"Does the top chunk contain the answer?" rewards big chunks: a whole-document chunk
contains every answer. Ohara is instead scored on what the LLM actually receives:

    answer_end_token  how many tokens into the context (chunks in prompt order) the
                      answer ends. Hit@B means the answer survives if the context is
                      cut to B tokens. Precise ranking and tight chunks score well;
                      bloated chunks push the answer past the budget.
    doc_rank          1-based rank of the first chunk from a gold document.

Answers are matched on letters and digits only ("Rs. 42,315.60" == "Rs 42315.60"),
so formatting differences between a PDF, a table cell and the label don't matter.
"""
from __future__ import annotations

import math
import re
from typing import Callable, Iterable, Sequence

_ALNUM = set("0123456789abcdefghijklmnopqrstuvwxyz")


def alnum(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch in _ALNUM)


def is_weak(needles: Iterable[str], min_len: int = 5) -> bool:
    """Answers like "60" or "0%" occur all over a document; they can't be located reliably."""
    return max((len(alnum(n)) for n in needles), default=0) < min_len


def _digit_continues(text: str, i: int, step: int) -> bool:
    """
    Is the number at text[i] continued by more digits in direction `step` (e.g. 2,000 -> 20,000)?
    Zero paise don't count: "33,571.00" is 33,571.
    """
    if step > 0 and re.match(r"\.0+(?![\d,]|\.\d)", text[i + 1:i + 12]):
        return False
    j = i + step
    if 0 <= j < len(text) and text[j].isdigit():
        return True
    # A thousands separator or decimal point followed by a digit: "2,000" inside "2,000,000"
    k = j + step
    return 0 <= j < len(text) and text[j] in ",." and 0 <= k < len(text) and text[k].isdigit()


def find_needle(text: str, needles: Iterable[str]) -> tuple[int, int] | None:
    """
    (start, end) character offsets in `text` of the earliest occurrence of any needle,
    comparing letters and digits only. A needle that starts or ends with a digit must not
    be part of a longer number ("Rs. 2,000" does not match inside "Rs. 20,000").
    """
    positions = [i for i, ch in enumerate(text) if ch.lower() in _ALNUM]
    stream = "".join(text[i].lower() for i in positions)
    best: tuple[int, int] | None = None
    for needle in needles:
        n = alnum(needle)
        if not n:
            continue
        k = stream.find(n)
        while k >= 0:
            start, end = positions[k], positions[k + len(n) - 1] + 1
            ok = not (n[0].isdigit() and _digit_continues(text, start, -1)) and not (
                n[-1].isdigit() and _digit_continues(text, end - 1, +1)
            )
            if ok:
                if best is None or start < best[0]:
                    best = (start, end)
                break
            k = stream.find(n, k + 1)
    return best


def answer_end_token(
    texts: Sequence[str], needles: Sequence[str], count_tokens: Callable[[str], int],
    is_gold: Sequence[bool] | None = None,
) -> int | None:
    """
    Token offset, within the concatenated context, at which the first answer occurrence ends.
    With `is_gold`, only those texts can hold it: "Rs. 5,00,000" in someone else's policy is
    not the answer.
    """
    before = 0
    for i, t in enumerate(texts):
        hit = find_needle(t, needles) if is_gold is None or is_gold[i] else None
        if hit is not None:
            return before + count_tokens(t[: hit[1]])
        before += count_tokens(t)
    return None


def doc_rank(doc_names: Sequence[str], gold: Iterable[str]) -> int | None:
    """1-based rank of the first chunk that comes from any of the gold documents."""
    gold = set(gold)
    for i, name in enumerate(doc_names, 1):
        if name in gold:
            return i
    return None


def percentile(xs: Sequence[float], p: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    k = (len(s) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _rate(hits: Iterable[bool]) -> float | None:
    hits = list(hits)
    return round(sum(hits) / len(hits), 3) if hits else None


BUDGETS = (512, 1024, 2048)


def aggregate(rows: list[dict]) -> dict:
    """Summarise per-question rows (see run_eval.evaluate_question) into one metrics dict."""
    strong = [r for r in rows if not r["weak"]]
    out = {
        "n": len(rows),
        "n_answer_scored": len(strong),
        "doc_recall@1": _rate(r["doc_rank"] == 1 for r in rows),
        "doc_recall@5": _rate(r["doc_rank"] is not None and r["doc_rank"] <= 5 for r in rows),
        "doc_mrr": round(sum(1 / r["doc_rank"] for r in rows if r["doc_rank"]) / len(rows), 3)
        if rows else None,
        "doc_recall@20_vector": _rate(
            r["doc_rank_vector"] is not None and r["doc_rank_vector"] <= 20 for r in rows
        ),
        "doc_recall_candidates": _rate(r["doc_in_candidates"] for r in rows if "doc_in_candidates" in r),
        "answer_in_context": _rate(r["answer_end_token"] is not None for r in strong),
        **{
            f"answer_hit@{b}": _rate(
                r["answer_end_token"] is not None and r["answer_end_token"] <= b for r in strong
            )
            for b in BUDGETS
        },
        "context_tokens_p50": percentile([r["context_tokens"] for r in rows], 50),
        "context_tokens_p95": percentile([r["context_tokens"] for r in rows], 95),
        "retrieval_ms_p50": percentile([r["retrieval_ms"] for r in rows], 50),
        "retrieval_ms_p95": percentile([r["retrieval_ms"] for r in rows], 95),
    }
    return {k: (round(v, 1) if isinstance(v, float) and k.endswith(("_p50", "_p95")) else v)
            for k, v in out.items()}


JUDGE_SCORE = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0, "no_answer": 0.0}


def aggregate_generation(rows: list[dict], spec: str, judged: bool) -> dict:
    """
    Answer quality of one model over rows whose row["gen"][spec] was filled by run_eval.

    A call that failed for good (model or judge) is neither right nor wrong, so the model gets
    no score at all: `complete` is False and `judge_score_range` says what the score would be
    if every failed one were wrong, or right.
    """
    gens = [r["gen"].get(spec, {"error": "never ran"}) for r in rows]
    n = len(gens)
    ok = [g for g in gens if not g.get("error")]
    graded = [g for g in ok if g.get("verdict") in JUDGE_SCORE]
    failed = n - len(graded if judged else ok)
    complete = n > 0 and failed == 0
    values = [g["value"] for g in ok if g.get("value")]
    points = sum(JUDGE_SCORE[g["verdict"]] for g in graded)
    scored = judged and complete
    out = {
        "n": n,
        "complete": complete,
        "errors": n - len(ok),
        "judge_errors": len(ok) - len(graded) if judged else 0,
        "judge_score": round(points / n, 3) if scored else None,
        **({"judge_score_range": [round(points / n, 3), round((points + failed) / n, 3)]}
           if judged and n and not complete else {}),
        **{v: _rate(g["verdict"] == v for g in graded) if scored else None for v in JUDGE_SCORE},
        "n_value": len(values),
        **{f"value_{v}": _rate(x == v for x in values) if complete else None
           for v in ("hit", "miss", "unclear")},
        # Judge and value check contradict each other: one of them is wrong, so read these
        "disagreements": sum(disagrees(g) for g in ok),
        "answer_s_p50": percentile([g["answer_s"] for g in ok], 50),
        "answer_s_p95": percentile([g["answer_s"] for g in ok], 95),
    }
    return {k: (round(v, 2) if isinstance(v, float) and k.endswith(("_p50", "_p95")) else v)
            for k, v in out.items()}


def disagrees(g: dict) -> bool:
    """The value is right but the judge says wrong, or the value is absent but the judge says correct."""
    return (g.get("value"), g.get("verdict")) in {
        ("hit", "incorrect"), ("hit", "no_answer"), ("miss", "correct")}
