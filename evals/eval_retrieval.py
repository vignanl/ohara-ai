#!/usr/bin/env python3
"""
Phase 0 retrieval evaluation for ragcore (Mimamsa).

Corpus:  EManual — Samsung Galaxy S10 (451 sections) +
                   Samsung Smart TV Remote (261 sections)
         Source: github.com/abhi1nandy2/EMNLP-2021-Findings

Ground truth: answer text (verbatim manual extract) is substring-matched against
              corpus sections; the containing chunk(s) are the relevant set.

Metrics: Recall@5, Precision@5, MRR
Runs:
  1. ChromaDB HNSW top-5 only          (no reranker)
  2. ChromaDB HNSW top-20 → bge-reranker-base → top-5

Usage:
    # Full eval (~10-15 min, requires Ollama)
    python evals/eval_retrieval.py

    # Ground-truth coverage only (fast, no models needed)
    python evals/eval_retrieval.py --analyze-gt

Data:
    eval_data/ must exist one directory above the mimamsa/ project root.
    Download script: evals/download_eval_data.sh
"""

import argparse
import json
import csv
import datetime
import re
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Optional

ROOT        = Path(__file__).parent.parent          # mimamsa/
DATA_DIR    = ROOT.parent / "eval_data"             # Personal Assistant/eval_data/
RESULTS_LOG = Path(__file__).parent / "results.jsonl"
sys.path.insert(0, str(ROOT))


def save_result(record: dict) -> None:
    record.setdefault("timestamp", datetime.datetime.now().isoformat(timespec="seconds"))
    with open(RESULTS_LOG, "a") as f:
        f.write(json.dumps(record) + "\n")
    print(f"\nResult saved → {RESULTS_LOG.relative_to(ROOT)}")


# ── Text helpers ──────────────────────────────────────────────────────────────

def norm(s: str) -> str:
    """Collapse all whitespace, strip."""
    return re.sub(r"\s+", " ", s).strip()


# ── Corpus + QA loading ───────────────────────────────────────────────────────

def load_corpus(path: Path) -> dict[str, str]:
    """Returns {section_id: normalized_joined_text}."""
    with open(path) as f:
        raw = json.load(f)
    return {
        k: norm(" ".join(v.get("text", [])))
        for k, v in raw.items()
        if norm(" ".join(v.get("text", [])))
    }


def load_qa(path: Path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


# ── Ground truth: section identification ─────────────────────────────────────

def find_gt_section(answer: str, corpus: dict[str, str]) -> Optional[str]:
    """
    Find the corpus section whose text contains the answer.
    Tries progressively shorter snippets (80 → 60 → 40 chars) to handle
    minor formatting differences at the start of the answer.
    Returns section_id or None.
    """
    ans = norm(answer)
    for length in (80, 60, 40):
        snippet = ans[:length]
        if not snippet:
            continue
        for sec_id, text in corpus.items():
            if snippet in text:
                return sec_id
    return None


# ── Chunking ──────────────────────────────────────────────────────────────────

def build_chunks(
    corpus: dict[str, str],
    prefix: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[dict]:
    """
    Chunk every section using ragcore's exact chunker.
    Returns list of {id, doc_id, text}.
    """
    from mimamsa.chunker.recursive import RecursiveTextChunker
    chunker = RecursiveTextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    out = []
    for sec_id, text in corpus.items():
        doc_id = f"{prefix}{sec_id}"
        for c in chunker.chunk(text, {"id": doc_id, "path": doc_id, "source": "eval"}):
            out.append({"id": c.id, "doc_id": doc_id, "text": c.text})
    return out


def find_gt_chunks(answer: str, section_chunks: list[dict]) -> list[str]:
    """
    Return IDs of chunks (from the GT section) that contain the answer text.
    An empty list means the answer spans a chunk boundary → exclude this question.
    """
    ans = norm(answer)
    found = []
    for chunk in section_chunks:
        chunk_text = norm(chunk["text"])
        for length in (80, 60, 40):
            snippet = ans[:length]
            if snippet and snippet in chunk_text:
                found.append(chunk["id"])
                break
    return found


# ── Passthrough reranker (Run 1: HNSW only) ───────────────────────────────────

from mimamsa.reranker.base import Reranker
from mimamsa.models import RankedChunk, RetrievedChunk


class PassthroughReranker(Reranker):
    """Return top-k candidates ordered by cosine similarity. No reranking."""

    def rerank(
        self, query: str, chunks: list[RetrievedChunk], top_k: int = 5
    ) -> list[RankedChunk]:
        return [
            RankedChunk(chunk=c.chunk, vector_score=c.score, rerank_score=c.score)
            for c in chunks[:top_k]
        ]


# ── Metrics ───────────────────────────────────────────────────────────────────

def recall_at_k(retrieved: list[str], relevant: set[str], k: int = 5) -> float:
    return 1.0 if any(cid in relevant for cid in retrieved[:k]) else 0.0


def precision_at_k(retrieved: list[str], relevant: set[str], k: int = 5) -> float:
    return sum(1 for cid in retrieved[:k] if cid in relevant) / k


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    for i, cid in enumerate(retrieved):
        if cid in relevant:
            return 1.0 / (i + 1)
    return 0.0


# ── Single eval pass ──────────────────────────────────────────────────────────

def run_pass(
    retrieval,
    qa_rows: list[dict],
    corpus: dict[str, str],
    chunks_by_doc: dict[str, list[dict]],
    prefix: str,
    top_k_retrieve: int,
    top_k_rerank: int,
) -> dict:
    r5s, p5s, rrs = [], [], []
    excluded_no_section = 0
    excluded_boundary = 0
    failures = []

    for row in qa_rows:
        answer = row["answer"].strip()
        question = row["question"].strip()

        gt_sec_id = find_gt_section(answer, corpus)
        if gt_sec_id is None:
            excluded_no_section += 1
            continue

        prefixed = f"{prefix}{gt_sec_id}"
        sec_chunks = chunks_by_doc.get(prefixed, [])
        gt_ids = find_gt_chunks(answer, sec_chunks)
        if not gt_ids:
            excluded_boundary += 1
            continue

        gt_set = set(gt_ids)
        ranked = retrieval.retrieve(
            question, top_k=top_k_rerank, top_k_retrieve=top_k_retrieve
        )
        retrieved_ids = [c.chunk.id for c in ranked]

        r5 = recall_at_k(retrieved_ids, gt_set, 5)
        p5 = precision_at_k(retrieved_ids, gt_set, 5)
        rr = reciprocal_rank(retrieved_ids, gt_set)
        r5s.append(r5)
        p5s.append(p5)
        rrs.append(rr)

        if r5 == 0.0:
            failures.append(question)

    n = len(r5s)
    return {
        "n_eval": n,
        "excluded_no_section": excluded_no_section,
        "excluded_boundary": excluded_boundary,
        "recall_5": sum(r5s) / n if n else 0.0,
        "precision_5": sum(p5s) / n if n else 0.0,
        "mrr": sum(rrs) / n if n else 0.0,
        "failures": failures,
    }


# ── Ground truth analysis (--analyze-gt, no models needed) ───────────────────

def analyze_gt(s10_corpus, s10_qa, tv_corpus, tv_qa, s10_chunks, tv_chunks):
    print("\n=== GROUND TRUTH COVERAGE ANALYSIS ===\n")

    chunks_by_doc_s10: dict[str, list[dict]] = defaultdict(list)
    for c in s10_chunks:
        chunks_by_doc_s10[c["doc_id"]].append(c)
    chunks_by_doc_tv: dict[str, list[dict]] = defaultdict(list)
    for c in tv_chunks:
        chunks_by_doc_tv[c["doc_id"]].append(c)

    for label, qa, corpus, chunks_by_doc, prefix in [
        ("S10",       s10_qa, s10_corpus, chunks_by_doc_s10, "s10__"),
        ("Smart TV",  tv_qa,  tv_corpus,  chunks_by_doc_tv,  "tv__"),
    ]:
        usable = 0
        no_sec = 0
        boundary = 0
        for row in qa:
            gt_sec = find_gt_section(row["answer"].strip(), corpus)
            if gt_sec is None:
                no_sec += 1
                continue
            gt_ids = find_gt_chunks(
                row["answer"].strip(),
                chunks_by_doc.get(f"{prefix}{gt_sec}", []),
            )
            if not gt_ids:
                boundary += 1
            else:
                usable += 1

        total = len(qa)
        print(f"  {label}: {total} questions")
        print(f"    Usable (GT chunk found):   {usable}/{total}")
        print(f"    Excluded — no GT section:  {no_sec}/{total}")
        print(f"    Excluded — spans boundary: {boundary}/{total}")

    total_chunks = len(s10_chunks) + len(tv_chunks)
    print(f"\n  Corpus: {len(s10_chunks)} S10 chunks + {len(tv_chunks)} TV chunks = {total_chunks} total")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--analyze-gt",
        action="store_true",
        help="Show GT coverage only (no embedding/retrieval — fast)",
    )
    args = parser.parse_args()

    # ── Load data ────────────────────────────────────────────────────────────
    print("Loading corpora and QA pairs...")
    s10_corpus = load_corpus(DATA_DIR / "s10_manual_corpus.json")
    tv_corpus  = load_corpus(DATA_DIR / "smart_tv_manual_corpus.json")
    s10_qa     = load_qa(DATA_DIR / "s10_qa.csv")
    tv_qa      = load_qa(DATA_DIR / "smart_tv_qa.csv")

    # ── Chunk with ragcore's exact parameters ─────────────────────────────────
    from mimamsa.config import MimamsaConfig
    config = MimamsaConfig.from_env()

    print(f"Chunking (chunk_size={config.chunk_size}, overlap={config.chunk_overlap})...")
    s10_chunks = build_chunks(s10_corpus, "s10__", config.chunk_size, config.chunk_overlap)
    tv_chunks  = build_chunks(tv_corpus,  "tv__",  config.chunk_size, config.chunk_overlap)

    if args.analyze_gt:
        analyze_gt(s10_corpus, s10_qa, tv_corpus, tv_qa, s10_chunks, tv_chunks)
        return

    # ── Index into isolated ChromaDB collection ───────────────────────────────
    from mimamsa.embedder.ollama import OllamaEmbedder
    from mimamsa.store.chroma import ChromaVectorStore
    from mimamsa.reranker.cross_encoder import CrossEncoderReranker
    from mimamsa.pipeline.retrieve import RetrievalPipeline
    from mimamsa.models import Chunk

    all_chunks = s10_chunks + tv_chunks

    print(f"\nCorpus: {len(s10_chunks)} S10 chunks + {len(tv_chunks)} TV chunks = {len(all_chunks)} total")
    print(f"Questions: {len(s10_qa)} S10 + {len(tv_qa)} TV = {len(s10_qa)+len(tv_qa)} total\n")

    embedder = OllamaEmbedder(
        model=config.embedder_model, base_url=config.ollama_base_url
    )
    ms_marco = CrossEncoderReranker()
    passthrough = PassthroughReranker()

    with tempfile.TemporaryDirectory() as tmpdir:
        store = ChromaVectorStore(persist_dir=tmpdir, collection_name="eval_phase0")

        # ── Embed and index ──────────────────────────────────────────────────
        BATCH = 64
        t0 = time.monotonic()
        print(f"Indexing {len(all_chunks)} chunks (batch={BATCH})...", flush=True)
        for i in range(0, len(all_chunks), BATCH):
            batch = all_chunks[i : i + BATCH]
            chunk_objs = [
                Chunk(id=c["id"], doc_id=c["doc_id"], text=c["text"],
                      metadata={"source": "eval"})
                for c in batch
            ]
            embeddings = embedder.embed([c.text for c in chunk_objs])
            store.upsert(chunk_objs, embeddings)
            done = min(i + BATCH, len(all_chunks))
            print(f"  {done}/{len(all_chunks)}", end="\r", flush=True)
        print(f"  Done in {time.monotonic()-t0:.1f}s\n")

        # Pre-group chunks by doc_id for GT lookup
        chunks_by_doc: dict[str, list[dict]] = defaultdict(list)
        for c in all_chunks:
            chunks_by_doc[c["doc_id"]].append(c)

        # ── Run 1: HNSW only ─────────────────────────────────────────────────
        print("Run 1: HNSW top-5, no reranker...", flush=True)
        ret_no_rerank = RetrievalPipeline(
            embedder=embedder, store=store, reranker=passthrough
        )
        r1_s10 = run_pass(ret_no_rerank, s10_qa, s10_corpus, chunks_by_doc, "s10__", 5, 5)
        r1_tv  = run_pass(ret_no_rerank, tv_qa,  tv_corpus,  chunks_by_doc, "tv__",  5, 5)

        # ── Run 2: HNSW → reranker ───────────────────────────────────────────
        print("Run 2: HNSW top-20 → bge-reranker-base → top-5...", flush=True)
        ret_rerank = RetrievalPipeline(
            embedder=embedder, store=store, reranker=ms_marco
        )
        r2_s10 = run_pass(ret_rerank, s10_qa, s10_corpus, chunks_by_doc, "s10__", 20, 5)
        r2_tv  = run_pass(ret_rerank, tv_qa,  tv_corpus,  chunks_by_doc, "tv__",  20, 5)

    # ── Combine across devices ────────────────────────────────────────────────
    def combine(a: dict, b: dict) -> dict:
        n = a["n_eval"] + b["n_eval"]
        if n == 0:
            return dict(n_eval=0, excluded_no_section=0, excluded_boundary=0,
                        recall_5=0.0, precision_5=0.0, mrr=0.0, failures=[])
        wa, wb = a["n_eval"] / n, b["n_eval"] / n
        return {
            "n_eval": n,
            "excluded_no_section": a["excluded_no_section"] + b["excluded_no_section"],
            "excluded_boundary":   a["excluded_boundary"]   + b["excluded_boundary"],
            "recall_5":    wa * a["recall_5"]    + wb * b["recall_5"],
            "precision_5": wa * a["precision_5"] + wb * b["precision_5"],
            "mrr":         wa * a["mrr"]         + wb * b["mrr"],
            "failures":    a["failures"] + b["failures"],
        }

    r1 = combine(r1_s10, r1_tv)
    r2 = combine(r2_s10, r2_tv)

    n_excluded = r1["excluded_no_section"] + r1["excluded_boundary"]
    delta_mrr  = r2["mrr"] - r1["mrr"]

    # ── Print results ─────────────────────────────────────────────────────────
    print(f"""
Corpus:               {len(all_chunks)} chunks ({len(s10_corpus)} S10 sections + {len(tv_corpus)} TV sections)
Eval questions:       {r1['n_eval']} (after excluding {n_excluded})
Excluded:             {n_excluded} (no GT section: {r1['excluded_no_section']}, spans boundary: {r1['excluded_boundary']})

--- Without reranker ---
Recall@5:             {r1['recall_5']:.2f}
Precision@5:          {r1['precision_5']:.2f}
MRR:                  {r1['mrr']:.2f}

--- With bge-reranker-base ---
Recall@5:             {r2['recall_5']:.2f}
Precision@5:          {r2['precision_5']:.2f}
MRR:                  {r2['mrr']:.2f}

Reranker delta MRR:   {delta_mrr:+.2f}

--- Failure analysis ---
Total failures (Recall@5 = 0):  {len(r1['failures'])}
Sample failure questions: {r1['failures'][:5]}
""")

    # ── Per-device breakdown ──────────────────────────────────────────────────
    print("--- Per-device breakdown ---")
    for label, nr, wr in [("S10", r1_s10, r2_s10), ("Smart TV", r1_tv, r2_tv)]:
        print(f"\n  {label} ({nr['n_eval']} eval questions):")
        print(f"    No-reranker  → R@5={nr['recall_5']:.2f}  P@5={nr['precision_5']:.2f}  MRR={nr['mrr']:.2f}")
        print(f"    With-reranker→ R@5={wr['recall_5']:.2f}  P@5={wr['precision_5']:.2f}  MRR={wr['mrr']:.2f}")
        print(f"    Excluded: no_section={nr['excluded_no_section']}  boundary={nr['excluded_boundary']}")

    # ── Persist results ───────────────────────────────────────────────────────
    from mimamsa.config import MimamsaConfig
    cfg = MimamsaConfig.from_env()
    for run_label, r_s10, r_tv, r_combined, reranker_name in [
        ("no-reranker",      r1_s10, r1_tv, r1, "none (passthrough)"),
        ("bge-reranker-base", r2_s10, r2_tv, r2, "BAAI/bge-reranker-base"),
    ]:
        save_result({
            "system":          "mimamsa",
            "run_label":       run_label,
            "embedding_model": cfg.embedder_model,
            "reranker":        reranker_name,
            "gt_method":       "chunk-level (chunk ID match)",
            "n_eval":          r_combined["n_eval"],
            "excluded":        r_combined["excluded_no_section"] + r_combined["excluded_boundary"],
            "overall": {
                "recall_5":    round(r_combined["recall_5"],    4),
                "precision_5": round(r_combined["precision_5"], 4),
                "mrr":         round(r_combined["mrr"],         4),
            },
            "s10": {
                "n":           r_s10["n_eval"],
                "recall_5":    round(r_s10["recall_5"],    4),
                "precision_5": round(r_s10["precision_5"], 4),
                "mrr":         round(r_s10["mrr"],         4),
            },
            "tv": {
                "n":           r_tv["n_eval"],
                "recall_5":    round(r_tv["recall_5"],    4),
                "precision_5": round(r_tv["precision_5"], 4),
                "mrr":         round(r_tv["mrr"],         4),
            },
        })


if __name__ == "__main__":
    main()
