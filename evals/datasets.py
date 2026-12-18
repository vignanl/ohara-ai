"""Eval datasets, each prepared as a folder of files plus questions with a gold document."""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

from evals.metrics import alnum, is_weak

EVALS_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVALS_DIR.parent
DEFAULT_EMANUAL_DIR = REPO_ROOT.parent / "eval_data"   # where download_eval_data.sh puts it


@dataclass
class Question:
    id: str
    question: str
    needles: list[str]      # strings that count as "the answer is here"
    gold_doc: str           # file name of the document that holds the answer
    group: str              # reporting slice: "s10", "tv", "insurance", ...
    weak: bool = False      # answer too short to locate; scored at document level only
    ambiguous: bool = False # several indexed documents could answer it (see dataset README)
    reference: str = ""     # full reference answer, for the LLM judge


@dataclass
class Dataset:
    name: str
    docs_dir: Path
    questions: list[Question]
    excluded: list[dict] = field(default_factory=list)   # {"id", "reason"}


def load_personal_in() -> Dataset:
    root = EVALS_DIR / "datasets" / "personal_in"
    questions = []
    for line in open(root / "questions.jsonl"):
        q = json.loads(line)
        questions.append(Question(
            id=q["id"],
            question=q["question"],
            needles=q["needles"],
            gold_doc=q["source_doc"],
            group=q["source_doc"].split("_")[0],
            weak=is_weak(q["needles"]),
            ambiguous=q.get("ambiguous", False),
            reference=q["answer"],
        ))
    return Dataset("personal_in", root / "documents", questions)


def load_emanual(work_dir: Path, data_dir: Path = DEFAULT_EMANUAL_DIR) -> Dataset:
    """
    EManual (Samsung Galaxy S10 + Smart TV manuals). Each manual section becomes one
    Markdown file, so a section is a "document" and the gold document is the section
    whose text contains the answer.
    """
    if not (data_dir / "s10_qa.csv").exists():
        raise FileNotFoundError(
            f"EManual data not found in {data_dir}. Run: bash evals/download_eval_data.sh"
        )
    docs_dir = work_dir / "emanual_docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    questions: list[Question] = []
    excluded: list[dict] = []

    for group, corpus_file, qa_file in [
        ("s10", "s10_manual_corpus.json", "s10_qa.csv"),
        ("tv", "smart_tv_manual_corpus.json", "smart_tv_qa.csv"),
    ]:
        sections: dict[str, str] = {}   # file name -> alnum text, for finding the gold section
        for sec_id, sec in json.load(open(data_dir / corpus_file)).items():
            body = "\n".join(sec.get("text", [])).strip()
            if not body:
                continue
            name = f"{group}__{sec_id}.md"
            (docs_dir / name).write_text(f"# {sec.get('title', '').strip()}\n\n{body}\n")
            sections[name] = alnum(body)

        for row in csv.DictReader(open(data_dir / qa_file)):
            qid = f"{group}-{row['question_id']}"
            answer = alnum(row["answer"])
            gold, needle = None, None
            # Answers are copied from the manual; match a prefix to tolerate small edits at the end
            for length in (120, 80, 60, 40):
                snippet = answer[:length]
                gold = next((n for n, t in sections.items() if snippet and snippet in t), None)
                if gold:
                    needle = snippet
                    break
            if gold is None:
                excluded.append({"id": qid, "reason": "answer text not found in any manual section"})
                continue
            questions.append(Question(qid, row["question"], [needle], gold, group,
                                      reference=row["answer"].strip()))

    return Dataset("emanual", docs_dir, questions, excluded)
