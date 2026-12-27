"""Eval datasets, each prepared as a folder of files plus questions with a gold document."""
from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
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
    gold_docs: list[str]    # file names of the documents that hold the answer; any one counts
    group: str              # reporting slice: "s10", "tv", "insurance", ...
    weak: bool = False      # answer too short to locate; scored at document level only
    ambiguous: bool = False # several indexed documents could answer it (see dataset README)
    reference: str = ""     # full reference answer, for the LLM judge


@dataclass
class Dataset:
    name: str
    docs_dir: Path
    questions: list[Question]
    expected: int           # questions the source has; a run stops if any went missing
    excluded: list[dict] = field(default_factory=list)   # {"id", "reason"}


def fingerprint(ds: Dataset) -> str:
    """Hash of the documents, questions and labels: runs with different ones don't compare."""
    h = hashlib.sha256()
    for p in sorted(ds.docs_dir.iterdir()):
        h.update(p.name.encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
    h.update(json.dumps([asdict(q) for q in ds.questions], sort_keys=True).encode())
    return h.hexdigest()[:12]


def load_personal_in() -> Dataset:
    root = EVALS_DIR / "datasets" / "personal_in"
    questions = []
    for line in open(root / "questions.jsonl"):
        q = json.loads(line)
        questions.append(Question(
            id=q["id"],
            question=q["question"],
            needles=q["needles"],
            gold_docs=[q["source_doc"], *q.get("also_in", [])],
            group=q["source_doc"].split("_")[0],
            weak=q.get("weak", False) or is_weak(q["needles"]),
            ambiguous=q.get("ambiguous", False),
            reference=q["answer"],
        ))
    return Dataset("personal_in", root / "documents", questions, expected=57)


def _sentences(answer: str, min_len: int = 20) -> list[str]:
    """The answer's sentences and menu-path steps as letters and digits, short ones dropped."""
    parts = (alnum(p) for p in re.split(r"(?<=[.!?:>])\s+|\n", answer))
    return [p for p in parts if len(p) >= min_len]


def gold_sections(answer: str, section_path: str, titles: dict[str, str], texts: dict[str, str]) -> list[str]:
    """
    The manual sections that hold an answer.

    The dataset names the section each answer was taken from ("Picture > Expert Settings").
    That label is used when a section with that title contains any of the answer; the same
    title can occur twice, so the text decides. Without such a section, it is the one
    holding most of the answer. Any other section holding (nearly) the whole answer counts
    too: the TV manual repeats some of its text. `titles` and `texts` are alnum strings.
    """
    parts = _sentences(answer)
    total = sum(map(len, parts))
    if not total:
        return []
    share = {n: sum(len(p) for p in parts if p in t) / total for n, t in texts.items()}
    best = max(share.values())
    if best == 0:
        return []
    named = alnum(section_path.split(">")[-1])
    gold = [n for n, t in titles.items() if t and t == named and share[n] > 0]
    if not gold:
        gold = [n for n, s in share.items() if s == best]
    return gold + [n for n, s in share.items() if s >= 0.95 and n not in gold]


def gold_needle(answer: str, gold: list[str], texts: dict[str, str]) -> str | None:
    """
    The last sentence of the answer that a gold section contains and no other section does,
    so finding it means the answer was read to its end. None when there is no such sentence.
    """
    for part in reversed(_sentences(answer, min_len=25)):
        holders = [n for n, t in texts.items() if part in t]
        if holders and set(holders) <= set(gold):
            return part
    return None


def load_emanual(work_dir: Path, data_dir: Path = DEFAULT_EMANUAL_DIR) -> Dataset:
    """
    EManual (Samsung Galaxy S10 + Smart TV manuals). Each manual section becomes one
    Markdown file, so a section is a "document"; see gold_sections for which ones count.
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
        titles: dict[str, str] = {}
        texts: dict[str, str] = {}
        for sec_id, sec in json.load(open(data_dir / corpus_file)).items():
            body = "\n".join(sec.get("text", [])).strip()
            if not body:
                continue
            name = f"{group}__{sec_id}.md"
            (docs_dir / name).write_text(f"# {sec.get('title', '').strip()}\n\n{body}\n")
            titles[name], texts[name] = alnum(sec.get("title", "")), alnum(body)

        for row in csv.DictReader(open(data_dir / qa_file)):
            qid = f"{group}-{row['question_id']}"
            gold = gold_sections(row["answer"], row["section_path"], titles, texts)
            if not gold:
                excluded.append({"id": qid, "reason": "answer text not found in any manual section"})
                continue
            needle = gold_needle(row["answer"], gold, texts)
            questions.append(Question(qid, row["question"], [needle] if needle else [], gold, group,
                                      weak=needle is None, reference=row["answer"].strip()))

    return Dataset("emanual", docs_dir, questions, expected=100, excluded=excluded)
