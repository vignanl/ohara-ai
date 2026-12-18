"""
LLM-as-judge: grade a generated answer against the dataset's reference answer.

The judge sees only the question, the reference and the candidate, never the retrieved
context, so it grades correctness, not faithfulness. One fixed judge model per comparison;
a judge from the same family as a candidate may favour it, so the judge is recorded with
every run and can be swapped (--judge).
"""
import json
import re

VERDICTS = ("correct", "partial", "incorrect", "no_answer")
SCORE = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0, "no_answer": 0.0}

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


def parse_verdict(text: str) -> dict:
    m = re.search(r"\{.*\}", text or "", re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            v = str(obj.get("verdict", "")).strip().lower()
            if v in VERDICTS:
                return {"verdict": v, "reason": str(obj.get("reason", ""))[:300]}
        except json.JSONDecodeError:
            pass
    low = (text or "").lower()
    for v in ("no_answer", "incorrect", "partial", "correct"):   # "correct" last: substring of others
        if f'"{v}"' in low or re.search(rf"\b{v}\b", low):
            return {"verdict": v, "reason": "unparsed judge output"}
    return {"verdict": "error", "reason": (text or "")[:300]}


def judge(llm, question: str, reference: str, answer: str) -> dict:
    prompt = JUDGE_TEMPLATE.format(question=question, reference=reference, answer=answer)
    return parse_verdict(llm.generate(JUDGE_SYSTEM, prompt))
