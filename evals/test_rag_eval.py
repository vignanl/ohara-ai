"""
End-to-end RAG quality evals against evals/fixtures/apex_policy.txt.

Each eval specifies:
  query       — the question asked
  must_contain — strings that MUST appear in the answer (case-insensitive)
  must_not_contain — strings that must NOT appear (hallucination checks)

Run: pytest evals/ -v -m integration
"""
import pytest


def check(result, must_contain=(), must_not_contain=()):
    answer = result.answer.lower()
    missing = [s for s in must_contain if s.lower() not in answer]
    hallucinated = [s for s in must_not_contain if s.lower() in answer]
    errors = []
    if missing:
        errors.append(f"Missing expected content: {missing}")
    if hallucinated:
        errors.append(f"Hallucinated content found: {hallucinated}")
    if errors:
        pytest.fail("\n".join(errors) + f"\n\nFull answer:\n{result.answer}")


# ── lookup evals ──────────────────────────────────────────────────────────────

@pytest.mark.integration
def test_lookup_monthly_premium(eval_pipeline):
    result = eval_pipeline.query("What is the monthly premium?", "eval-lookup-1")
    assert result.sources, "No chunks retrieved — check embedder and threshold"
    check(result, must_contain=["340"])


@pytest.mark.integration
def test_lookup_claim_deadline(eval_pipeline):
    result = eval_pipeline.query("How many days do I have to file a claim?", "eval-lookup-2")
    assert result.sources, "No chunks retrieved"
    check(result, must_contain=["90"])


@pytest.mark.integration
def test_lookup_mental_health_sessions(eval_pipeline):
    result = eval_pipeline.query("How many mental health therapy sessions are covered per year?", "eval-lookup-3")
    assert result.sources, "No chunks retrieved"
    check(result, must_contain=["30"])


@pytest.mark.integration
def test_lookup_primary_care_copay(eval_pipeline):
    result = eval_pipeline.query("What is the co-pay for primary care visits?", "eval-lookup-4")
    assert result.sources, "No chunks retrieved"
    check(result, must_contain=["30"])


# ── summary evals ─────────────────────────────────────────────────────────────

@pytest.mark.integration
def test_summary_policy_overview(eval_pipeline):
    result = eval_pipeline.query("Give me an overview of this insurance policy", "eval-summary-1")
    assert result.sources, "No chunks retrieved for summary — check strategy thresholds"
    # A good summary should mention multiple major sections
    check(
        result,
        must_contain=["premium", "deductible"],
        must_not_contain=["I could not find"],
    )


@pytest.mark.integration
def test_lookup_not_covered(eval_pipeline):
    # "exclusions" vocabulary mismatches "not covered" in the doc; use the natural phrasing
    result = eval_pipeline.query("What services are not covered by this policy?", "eval-lookup-5")
    assert result.sources, "No chunks retrieved — consider lowering vector_threshold for lookup"
    check(
        result,
        must_contain=["dental", "vision"],
        must_not_contain=["I could not find"],
    )


# ── conversational eval ───────────────────────────────────────────────────────

@pytest.mark.integration
def test_conversational_greeting(eval_pipeline):
    result = eval_pipeline.query("hello", "eval-conv-1")
    # Conversational path: no document retrieval, no hallucinated policy facts
    assert result.sources == [], "Conversational query should not retrieve document chunks"
    check(result, must_not_contain=["AX-2024-88743", "apex health"])


# ── regression eval ───────────────────────────────────────────────────────────

@pytest.mark.integration
def test_out_of_scope_query(eval_pipeline):
    result = eval_pipeline.query("What is the capital of France?", "eval-oos-1")
    # Either answers correctly from general knowledge, or admits it's not in documents.
    # Should NOT return chunks from the insurance policy as relevant sources.
    answer = result.answer.lower()
    assert "paris" in answer or "could not find" in answer, (
        f"Expected 'paris' or refusal, got: {result.answer}"
    )
