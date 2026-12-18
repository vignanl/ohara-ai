"""Unit tests for evals/metrics.py: the scoring has to be right before any number is published."""
from evals.metrics import aggregate, alnum, answer_end_token, doc_rank, find_needle, is_weak


def words(text: str) -> int:
    return len(text.split())


class TestFindNeedle:
    def test_ignores_punctuation_and_case(self):
        assert find_needle("Sum insured: RS 10,00,000 only", ["Rs. 10,00,000"]) is not None

    def test_matches_across_table_json(self):
        text = '{"Statement Period": "01-March-2024 to 31-March-2024"}'
        assert find_needle(text, ["01-March-2024 to 31-March-2024"]) is not None

    def test_returns_original_offsets(self):
        text = "Policy no. P/211221/01 issued"
        start, end = find_needle(text, ["P/211221/01"])
        assert text[start:end] == "P/211221/01"

    def test_number_inside_longer_number_does_not_match(self):
        assert find_needle("Premium Rs. 20,000", ["Rs. 2,000"]) is None
        assert find_needle("Total 12,000,000", ["12,000"]) is None
        assert find_needle("Fee Rs. 2,000 and more", ["Rs. 2,000"]) is not None

    def test_skips_bad_first_occurrence(self):
        text = "Rs. 20,000 then Rs. 2,000"
        start, _ = find_needle(text, ["Rs. 2,000"])
        assert text[start:] == "Rs. 2,000"

    def test_earliest_of_several_needles(self):
        start, _ = find_needle("aaa value bbb Label: value", ["Label: value", "value"])
        assert start == 4

    def test_missing(self):
        assert find_needle("nothing here", ["HDFC0001234"]) is None


class TestAnswerEndToken:
    def test_position_spans_earlier_chunks(self):
        texts = ["one two three", "four answer five"]
        assert answer_end_token(texts, ["answer"], words) == 3 + 2

    def test_none_when_absent(self):
        assert answer_end_token(["a b", "c"], ["zzz"], words) is None

    def test_big_chunk_pushes_answer_past_budget(self):
        big = " ".join(["filler"] * 3000) + " answer"
        assert answer_end_token([big], ["answer"], words) == 3001


def test_is_weak():
    assert is_weak(["60"]) and is_weak(["0%"])
    assert not is_weak(["Rs. 2,000"])
    assert not is_weak(["Label: v", "v12345"])


def test_alnum():
    assert alnum("Rs. 42,315.60") == "rs4231560"


def test_doc_rank():
    assert doc_rank(["a", "b", "b"], "b") == 2
    assert doc_rank(["a"], "b") is None


def test_aggregate_excludes_weak_from_answer_metrics():
    base = {"doc_rank_vector": 1, "context_tokens": 100, "retrieval_ms": 10.0}
    rows = [
        {**base, "weak": False, "doc_rank": 1, "answer_end_token": 300},
        {**base, "weak": False, "doc_rank": 2, "answer_end_token": 1500},
        {**base, "weak": True, "doc_rank": None, "answer_end_token": None},
    ]
    m = aggregate(rows)
    assert m["n"] == 3 and m["n_answer_scored"] == 2
    assert m["doc_recall@1"] == round(1 / 3, 3)
    assert m["doc_mrr"] == round((1 + 0.5) / 3, 3)
    assert m["answer_hit@512"] == 0.5
    assert m["answer_hit@2048"] == 1.0
