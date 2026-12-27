"""The safety checks around a run: known scores, and stopping when something is off."""
import dataclasses
import json
import re

import pytest

import evals.run_eval as run_eval
from evals.controls import (NO_ANSWER, ControlFailure, altered, check_dataset, check_judge, check_scoring,
                            judge_cases, swapped)
from evals.datasets import Dataset, Question, fingerprint, load_personal_in
from ohara.models import Chunk, RankedChunk


@pytest.fixture
def ds():
    return load_personal_in()


def _first(ds, **changes):
    return dataclasses.replace(ds, questions=[dataclasses.replace(ds.questions[0], **changes), *ds.questions[1:]])


def test_personal_set_passes(ds):
    check_dataset(ds)
    check_scoring(ds, value_check=True)


@pytest.mark.parametrize("changes,says", [
    ({"id": "q_0002"}, "duplicate id"), ({"gold_docs": []}, "no gold document"),
    ({"gold_docs": ["gone.pdf"]}, "does not exist"), ({"reference": " "}, "empty question or reference"),
    ({"question": ""}, "empty question or reference"), ({"needles": []}, "nothing to locate")])
def test_bad_labels_stop_the_run(ds, changes, says):
    with pytest.raises(ControlFailure, match=says):
        check_dataset(_first(ds, **changes))


def test_missing_questions_stop_the_run(ds):
    with pytest.raises(ControlFailure, match="56 questions loaded, expected 57"):
        check_dataset(dataclasses.replace(ds, questions=ds.questions[1:]))
    check_dataset(dataclasses.replace(ds, questions=ds.questions[1:], excluded=[{"id": "q_0001"}]))


@pytest.mark.parametrize("target,broken,says", [
    ("doc_rank", lambda names, gold: 1, "document rank"),
    ("doc_rank", lambda names, gold: 2, "document rank"),
    ("answer_end_token", lambda t, n, c, g: 0, "perfect context"),
    ("answer_end_token", lambda t, n, c, g: c(t[0]), "wrong document"),
    ("answer_end_token", lambda t, n, c, g: c(t[0]) if g[0] else None, "unrelated text"),
    ("check_value", lambda a, n, q: "hit", "another question's answer"),
    ("check_value", lambda a, n, q: "miss", "the reference"),
    ("check_value", lambda a, n, q: "hit" if a and "find" not in a else "miss", "a changed digit")])
def test_a_broken_scorer_is_caught(ds, monkeypatch, target, broken, says):
    monkeypatch.setattr(f"evals.controls.{target}", broken)
    with pytest.raises(ControlFailure) as e:
        check_scoring(dataclasses.replace(ds, questions=ds.questions[:2]), value_check=True)
    assert says in str(e.value)


def test_altered_and_swapped(ds):
    assert altered("Rs. 33,571 only") == "Rs. 33,572 only" and altered("9") == "0" and altered("none") == "none"
    assert all(swapped(ds, i).reference != q.reference for i, q in enumerate(ds.questions))
    with pytest.raises(ControlFailure):
        swapped(dataclasses.replace(ds, questions=ds.questions[:1]), 0)


def _good_judge(q, answer):
    v = "correct" if answer == q.reference else "no_answer" if answer == NO_ANSWER else "incorrect"
    return {"verdict": v, "reason": ""}


def test_judge_check(ds):
    cases = judge_cases(ds)
    assert {c[0].id for c in cases if c[1] == "perfect"} == {f"q_{i:04}" for i in range(1, 49, 4)}
    assert {(k, want) for _, k, _, want in cases} == {
        ("perfect", 1.0), ("swapped", 0.0), ("no answer", 0.0), ("changed digit", 0.0)}
    assert check_judge(ds, _good_judge) == len(cases)


@pytest.mark.parametrize("verdict", ["correct", "partial", "incorrect", "error"])
def test_a_judge_with_one_opinion_is_rejected(ds, verdict):
    with pytest.raises(ControlFailure):
        check_judge(ds, lambda q, a: {"verdict": verdict})


def test_one_wrong_grade_is_enough(ds):
    bad = judge_cases(ds)[-1]
    with pytest.raises(ControlFailure, match=r"1 problems"):
        check_judge(ds, lambda q, a: {"verdict": "correct"} if (q, a) == (bad[0], bad[2]) else _good_judge(q, a))


def test_ingest_problems_stop_the_run(ds):
    names = {d for q in ds.questions for d in q.gold_docs}
    run_eval.check_ingest(ds, [], names)
    with pytest.raises(ControlFailure, match="a.pdf: broken"):
        run_eval.check_ingest(ds, [("/x/a.pdf", "broken")], names)
    with pytest.raises(ControlFailure, match="q_0050: none of its documents"):
        run_eval.check_ingest(ds, [], names - {"bank_hdfc_arjun_mar2024.xlsx"})


@pytest.mark.parametrize("head,status,ok", [("abc", "", True), ("", "", False), ("abc", " M x.py", False)])
def test_only_committed_code_is_recorded(monkeypatch, head, status, ok):
    monkeypatch.setattr(run_eval, "_git", lambda *a: head if a[0] == "rev-parse" else status)
    if ok:
        run_eval.require_recordable()
    else:
        with pytest.raises(ControlFailure):
            run_eval.require_recordable()


def test_fingerprint_changes_with_labels_and_documents(tmp_path):
    (tmp_path / "a.md").write_text("one")
    ds = Dataset("x", tmp_path, [Question("1", "q", ["n"], ["a.md"], "g")], expected=1)
    before = fingerprint(ds)
    assert before == fingerprint(ds)
    ds.questions[0].gold_docs = ["b.md"]
    relabelled = fingerprint(ds)
    (tmp_path / "a.md").write_text("two")
    assert len({before, relabelled, fingerprint(ds)}) == 3


# ---- the answer and judge stage, with scripted models ----

class ScriptedModel:
    """Answers with reply(prompt); an Exception is raised instead of returned."""
    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def generate(self, system, user):
        self.calls += 1
        out = self.reply(user)
        if isinstance(out, Exception):
            raise out
        return out


def _judge_model(prompt):
    """Grades by looking for the reference in the candidate, like a perfect judge would here."""
    ref = re.search(r"REFERENCE ANSWER.*?:\n(.*?)\n\nCANDIDATE", prompt, re.S)[1]
    cand = re.search(r"CANDIDATE ANSWER:\n(.*?)\n\nGrade", prompt, re.S)[1]
    v = "correct" if cand == ref else "no_answer" if cand == NO_ANSWER else "incorrect"
    return json.dumps({"verdict": v, "reason": "r"})


@pytest.fixture
def stage(ds, monkeypatch):
    """Runs generate_answers over the first 6 questions with the given answer and judge replies."""
    monkeypatch.setattr(run_eval.time, "sleep", lambda s: None)

    def run(answer, judge=_judge_model, judged=True):
        qs = {q.question: q for q in ds.questions}
        models = {"openrouter:a": ScriptedModel(lambda p: answer(next(q for t, q in qs.items() if t in p))),
                  "openrouter:j": ScriptedModel(judge)}
        monkeypatch.setattr(run_eval, "build_eval_llm", models.__getitem__)
        rows = [{"id": q.id, "ambiguous": q.ambiguous} for q in ds.questions[:6]]
        chunk = RankedChunk(chunk=Chunk(id="c", doc_id="d", text="context", metadata={}), vector_score=1, rerank_score=1)
        run_eval.generate_answers(ds, rows, [("lookup", [chunk])] * 6, None_retrieval, None,
                                  ["openrouter:a"], "openrouter:j" if judged else None, workers=2)
        return rows, run_eval.aggregate_generation(rows, "openrouter:a", judged), models
    return run


class None_retrieval:
    retrieval = None


def test_perfect_model_scores_100(stage):
    rows, out, models = stage(lambda q: q.reference)
    assert out["complete"] and out["judge_score"] == 1.0 and out["value_hit"] == 1.0
    assert out["n_value"] == 4      # q_0004 and q_0005 are too short to look for
    assert models["openrouter:a"].strict and all("disagrees" in r["gen"]["openrouter:a"] for r in rows)


@pytest.mark.parametrize("answer", [lambda q: "", lambda q: NO_ANSWER, lambda q: "Rs. 7"])
def test_empty_and_wrong_models_score_0(stage, answer):
    _, out, _ = stage(answer)
    assert out["complete"] and out["judge_score"] == 0.0 and out["value_hit"] == 0.0


def test_a_model_that_keeps_failing_gets_no_score(stage):
    rows, out, models = stage(lambda q: TimeoutError("slow") if q.id == "q_0003" else q.reference)
    assert not out["complete"] and out["judge_score"] is None and out["errors"] == 1
    assert out["judge_score_range"] == [0.833, 1.0]
    assert models["openrouter:a"].calls == 5 + run_eval.ATTEMPTS
    assert "TimeoutError" in rows[2]["gen"]["openrouter:a"]["error"]


def test_a_failure_that_goes_away_is_not_a_failure(stage):
    seen = set()

    def flaky(q):
        if q.id in seen:
            return q.reference
        seen.add(q.id)
        return ConnectionError("blip")
    assert stage(flaky)[1]["judge_score"] == 1.0


def test_a_bad_judge_stops_the_run_before_any_answer(stage, monkeypatch):
    calls = []
    with pytest.raises(ControlFailure):
        stage(lambda q: calls.append(q) or "x", judge=lambda p: '{"verdict": "correct"}')
    assert calls == []


def test_unreadable_grades_make_the_result_incomplete(stage):
    # Fine on the known answers, then prose for the real ones
    _, out, _ = stage(lambda q: "ZZZ", judge=lambda p: "It is correct." if "ZZZ" in p else _judge_model(p))
    assert not out["complete"] and out["judge_errors"] == 6 and out["judge_score"] is None


def test_without_a_judge_only_values_are_checked(stage):
    _, out, _ = stage(lambda q: q.reference, judged=False)
    assert out["complete"] and out["value_hit"] == 1.0 and out["judge_score"] is None


# ---- one question through retrieval scoring ----

def _hit(doc, text, vector=0.5, rerank=0.9):
    return RankedChunk(chunk=Chunk(id=doc + text[:3], doc_id=doc, text=text,
                                   metadata={"source_path": f"/docs/{doc}", "chunk_type": "text"}),
                       vector_score=vector, rerank_score=rerank)


class _Retrieval:
    def __init__(self, vector, candidates, read_units):
        self.vector, self.cands, self.read_units, self.asked = vector, candidates, read_units, []
        self.embedder = self.store = self

    def embed_query(self, q):
        return q

    def search(self, embedding, top_k):
        self.asked.append(("vector", top_k))
        return self.vector

    def candidates(self, q, top_k):
        self.asked.append(("candidates", top_k))
        return self.cands


@pytest.mark.parametrize("read_units,top_k", [(object(), 30), (None, 20)])
def test_question_row_is_scored_by_hand(read_units, top_k):
    class QP:
        retrieval = _Retrieval([_hit("a", "x")], [_hit("a", "x"), _hit("gold", "y")], read_units)

        def retrieve_context(self, q):
            return "lookup", [_hit("a", "pays Rs. 33,571"), _hit("gold", "the premium is 33,571 in all", 0.61234, 0.71234)]
    q = Question("1", "how much?", ["33,571"], ["gold"], "g")
    row, query_type, ctx = run_eval.evaluate_question(q, QP(), lambda s: len(s.split()))
    assert row["doc_rank"] == 2 and row["doc_rank_vector"] is None and row["doc_in_candidates"] is True
    assert row["answer_end_token"] == 3 + 4 and row["context_tokens"] == 9 and row["n_candidates"] == 2
    assert row["context"][1] == {"doc": "gold", "chunk_type": "text", "tokens": 6, "rerank": 0.712, "vector": 0.612}
    assert QP.retrieval.asked == [("vector", 20), ("candidates", top_k)]
    assert 0 <= row["retrieval_ms"] < 1000 and query_type == "lookup" and len(ctx) == 2
    miss = dataclasses.replace(q, gold_docs=["other"])
    assert run_eval.evaluate_question(miss, QP(), len)[0]["doc_in_candidates"] is False


def test_personal_labels_are_read_as_written(ds):
    assert sum(not q.ambiguous for q in ds.questions) == 39
    assert {q.group for q in ds.questions} == {"insurance", "tax", "utility", "bank"}


def _tiny(tmp_path, *references, **kw):
    (tmp_path / "a.md").write_text("x")
    return Dataset("x", tmp_path, [Question(str(i), "q", [r], ["a.md"], "g", reference=r, **kw)
                                   for i, r in enumerate(references)], expected=len(references))


def test_swapped_answer_is_never_part_of_the_right_one(tmp_path):
    ds = _tiny(tmp_path, "30", "48", "30 days", "130")
    assert swapped(ds, 0).reference == "48" and swapped(ds, 2).reference in ("48", "130")


def test_weak_questions_without_a_needle_are_fine(tmp_path):
    ds = _tiny(tmp_path, "30", "48", weak=True)
    ds.questions[0].needles = []
    check_dataset(ds)
    check_scoring(ds, value_check=True)


def test_changed_digit_only_when_the_value_is_the_whole_reference(ds):
    assert all(q.reference in q.needles for q, kind, *_ in judge_cases(ds) if kind == "changed digit")


def test_local_models_run_one_at_a_time():
    assert [run_eval.parallel(s, 8) for s in ("server", "ollama:x", "compat:m@u", "openrouter:a/b")] == [1, 1, 1, 8]


def test_latency_is_a_duration(stage):
    rows, _, _ = stage(lambda q: q.reference)
    assert all(0 <= r["gen"]["openrouter:a"]["answer_s"] < 5 for r in rows)
