"""
Known-score checks, run before a dataset is measured. If answers that must score 100% or 0%
don't, the scorer is broken and the run stops before anything is spent on it.

    check_dataset   labels are complete: ids unique, gold files exist, expected question count
    check_scoring   retrieval metrics and the value check, on made-up contexts and answers
    check_judge     the real judge model, on answers whose grade is known
"""
from __future__ import annotations

import re

from evals.datasets import Dataset, Question
from evals.metrics import JUDGE_SCORE, alnum, answer_end_token, doc_rank
from evals.values import check_value

NO_ANSWER = "I could not find this information in your documents."


class ControlFailure(SystemExit):
    """The evals can't be trusted as they are; stops the run with a readable message."""


def _stop(what: str, failures: list[str]) -> None:
    if failures:
        shown = "\n  ".join(failures[:10])
        raise ControlFailure(f"STOPPED: {what} ({len(failures)} problems)\n  {shown}")


def check_dataset(ds: Dataset) -> None:
    bad = []
    total = len(ds.questions) + len(ds.excluded)
    if total != ds.expected:
        bad.append(f"{total} questions loaded, expected {ds.expected}")
    ids = [q.id for q in ds.questions]
    bad += [f"{i}: duplicate id" for i in sorted({i for i in ids if ids.count(i) > 1})]
    for q in ds.questions:
        if not q.gold_docs:
            bad.append(f"{q.id}: no gold document")
        bad += [f"{q.id}: gold document {d} does not exist" for d in q.gold_docs
                if not (ds.docs_dir / d).is_file()]
        if not q.question.strip() or not q.reference.strip():
            bad.append(f"{q.id}: empty question or reference")
        if not q.weak and not q.needles:
            bad.append(f"{q.id}: nothing to locate, but not marked weak")
    _stop(f"{ds.name} is incomplete", bad)


def swapped(ds: Dataset, i: int) -> Question:
    """Another question whose reference is clearly a different answer."""
    n, a = len(ds.questions), alnum(ds.questions[i].reference)
    for step in range(n // 2, n // 2 + n):
        other = ds.questions[(i + step) % n]
        b = alnum(other.reference)
        if a not in b and b not in a:
            return other
    raise ControlFailure(f"STOPPED: {ds.name} has no two different answers to compare")


def altered(text: str) -> str:
    """The same answer with its last digit changed: 33,571 -> 33,572."""
    m = re.search(r"\d(?=\D*$)", text)
    return text if m is None else text[:m.start()] + str((int(m[0]) + 1) % 10) + text[m.end():]


def check_scoring(ds: Dataset, value_check: bool) -> None:
    bad = []
    count = lambda s: len(s.split())
    for i, q in enumerate(ds.questions):
        gold, other = q.gold_docs[0], "not-a-gold-document"
        if doc_rank([other, gold], q.gold_docs) != 2 or doc_rank([other], q.gold_docs) is not None:
            bad.append(f"{q.id}: document rank is wrong")
        if q.weak:
            continue
        text = "some text before " + q.needles[0]
        if answer_end_token([text], q.needles, count, [True]) != count(text):
            bad.append(f"{q.id}: answer not located in a perfect context")
        if answer_end_token([text], q.needles, count, [False]) is not None:
            bad.append(f"{q.id}: answer counted in the wrong document")
        if answer_end_token(["nothing relevant"], q.needles, count, [True]) is not None:
            bad.append(f"{q.id}: answer found in an unrelated text")
        if not value_check:
            continue
        for name, answer, allowed in [
            ("the reference", q.reference, {"hit"}),
            ("a rupee sign for Rs.", re.sub(r"Rs\.?\s*", "₹", q.reference), {"hit"}),
            ("another question's answer", swapped(ds, i).reference, {"miss", "unclear"}),
            ("an empty answer", "", {"miss"}),
            ("no answer found", NO_ANSWER, {"miss"}),
        ] + ([("a changed digit", altered(q.needles[-1]), {"miss"})]
             if re.search(r"\d", q.needles[-1]) and len(q.needles[-1].split(" to ")) == 1 else []):
            got = check_value(answer, q.needles, q.question)
            if got not in allowed:
                bad.append(f"{q.id}: {name} scored {got}: {answer[:60]!r}")
    _stop(f"scoring check on {ds.name} failed", bad)


def judge_cases(ds: Dataset, n: int = 12) -> list[tuple[Question, str, str, float]]:
    """(question, kind, answer, the score it must get) for n questions spread over the dataset."""
    step = max(1, len(ds.questions) // n)
    cases = []
    for i in range(0, len(ds.questions), step)[:n]:
        q = ds.questions[i]
        cases += [(q, "perfect", q.reference, 1.0),
                  (q, "swapped", swapped(ds, i).reference, 0.0),
                  (q, "no answer", NO_ANSWER, 0.0)]
        # Only when the value is the whole reference; else a changed digit can be "partial"
        if q.reference in q.needles and altered(q.reference) != q.reference:
            cases.append((q, "changed digit", altered(q.reference), 0.0))
    return cases


def check_judge(ds: Dataset, grade, run_all=map) -> int:
    """
    `grade(question, answer)` returns a verdict dict. `run_all` is map, or a thread pool's map.
    Returns the number of answers graded.
    """
    cases = judge_cases(ds)
    verdicts = list(run_all(lambda c: grade(c[0], c[2]), cases))
    bad = []
    for (q, kind, answer, want), v in zip(cases, verdicts, strict=True):
        if JUDGE_SCORE.get(v["verdict"]) != want:
            bad.append(f"{q.id} {kind} answer {answer[:50]!r} judged {v['verdict']}: {v.get('reason', '')[:120]}")
    _stop(f"the judge got known answers of {ds.name} wrong", bad)
    return len(cases)
