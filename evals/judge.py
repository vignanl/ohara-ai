"""
LLM-as-judge: grade a generated answer against the dataset's reference answer.

The judge sees only the question, the reference and the candidate, never the retrieved
context, so it grades correctness, not faithfulness. One fixed judge model per comparison;
a judge from the same family as a candidate may favour it, so the judge is recorded with
every run and can be swapped (--judge).
"""
import re

VERDICTS = ("correct", "partial", "incorrect", "no_answer")

JUDGE_SYSTEM = "You grade answers from a document question-answering system. Reply with JSON only."

JUDGE_TEMPLATE = """QUESTION:
{question}

REFERENCE ANSWER (ground truth, taken from the user's document):
{reference}

CANDIDATE ANSWER:
{answer}

Grade the candidate against the reference.
- "correct": states every key fact of the reference (names, numbers, dates, steps). Different
  wording or number formatting is fine (Rs. 10,00,000 = 10 lakh = 1,000,000). Extra true
  detail is fine.
- "partial": some key facts right, some missing; or the right answer mixed with a wrong one.
- "incorrect": wrong or contradicting key facts, or answers a different question.
- "no_answer": says it cannot find the information, or declines.

Return exactly: {{"verdict": "correct|partial|incorrect|no_answer", "reason": "<one short sentence>"}}"""


_VERDICT_FIELD = re.compile(r'"verdict"\s*:\s*"([^"]*)"', re.I)


def parse_verdict(text: str) -> dict:
    """
    Only an explicit "verdict" field counts. Prose is never interpreted ("The answer is not
    correct" contains "correct"), and two different verdicts in one reply are an error.
    """
    text = text or ""
    found = {v.strip().lower() for v in _VERDICT_FIELD.findall(text)}
    if len(found) != 1 or not found <= set(VERDICTS):
        return {"verdict": "error", "reason": f"unreadable judge reply: {text[:250]}"}
    reason = re.search(r'"reason"\s*:\s*"(.*)"', text, re.S)
    return {"verdict": found.pop(), "reason": reason.group(1)[:300] if reason else ""}


def judge(llm, question: str, reference: str, answer: str) -> dict:
    if not answer.strip():
        return {"verdict": "no_answer", "reason": "empty answer"}
    prompt = JUDGE_TEMPLATE.format(question=question, reference=reference, answer=answer)
    return parse_verdict(llm.generate(JUDGE_SYSTEM, prompt))
