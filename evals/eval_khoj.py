#!/usr/bin/env python3
"""
Phase 0 retrieval evaluation — Khoj (docker) on EManual benchmark.

Ingests Samsung Galaxy S10 + Smart TV EManual corpus into a locally-running
Khoj instance and measures Recall@5, Precision@5, MRR using the same 73
eval questions used by eval_retrieval.py.

TRUE APPLES-TO-APPLES COMPARISON
  Both systems are measured by the same criterion: did any top-5 retrieved
  chunk contain the answer text?

  Mimamsa (eval_retrieval.py): verified via chunk ID — GT chunk ID must appear
  in the top-5 retrieved IDs.

  Khoj (this script): verified via entry text — the `entry` field returned by
  Khoj's /api/search is substring-matched against the answer (same 80→60→40
  char progressive match). No dependency on Khoj's internal chunk IDs.

  These are equivalent: both check "did you retrieve the chunk containing the
  answer?" The same exclusion rules apply to both (no GT section: 21 questions;
  answer spans Mimamsa chunk boundary: 6 questions → 73 usable questions).

SETUP
    # 1. Clone and start Khoj
    git clone https://github.com/khoj-ai/khoj
    cd khoj

    # Edit docker-compose.yml — set these two vars under the server service:
    #   KHOJ_DJANGO_SECRET_KEY=any-long-random-string
    #   KHOJ_ADMIN_PASSWORD=yourpassword

    docker compose up -d
    docker compose logs -f server   # wait for "Khoj is ready to engage"

    # 2. Get an API token
    #   Open http://localhost:42110 → Settings → API Keys → create a token
    #   OR set ANONYMOUS_MODE=true in docker-compose.yml to skip auth entirely

    # 3. Run eval (from mimamsa/ project root)
    export KHOJ_API_KEY=your-token    # omit if anonymous mode
    python evals/eval_khoj.py

    # Corpus already uploaded from a previous run? Skip ingestion:
    python evals/eval_khoj.py --skip-ingest

    # Check GT coverage without starting Khoj:
    python evals/eval_khoj.py --analyze-gt

    # Debug response format (prints first raw Khoj response):
    python evals/eval_khoj.py --skip-ingest --inspect

DATA
    eval_data/ must exist one directory above mimamsa/.
    Download: bash evals/download_eval_data.sh

ENV VARS
    KHOJ_BASE_URL   default: http://localhost:42110
    KHOJ_API_KEY    optional; required if anonymous mode is off
"""

import argparse
import csv
import datetime
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Optional

import requests

ROOT        = Path(__file__).parent.parent          # mimamsa/
DATA_DIR    = ROOT.parent / "eval_data"             # Personal Assistant/eval_data/
RESULTS_LOG = Path(__file__).parent / "results.jsonl"
sys.path.insert(0, str(ROOT))

BASE_URL      = os.getenv("KHOJ_BASE_URL", "http://localhost:42110").rstrip("/")
API_KEY       = os.getenv("KHOJ_API_KEY", "")
UPLOAD_BATCH  = 50    # sections per PATCH /api/content request
SEARCH_TOP_K  = 5


def save_result(record: dict) -> None:
    record.setdefault("timestamp", datetime.datetime.now().isoformat(timespec="seconds"))
    with open(RESULTS_LOG, "a") as f:
        f.write(json.dumps(record) + "\n")
    print(f"\nResult saved → {RESULTS_LOG.relative_to(ROOT)}")


# ── Text helpers ──────────────────────────────────────────────────────────────

def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


# ── Corpus / QA loading (identical to eval_retrieval.py) ─────────────────────

def load_corpus(path: Path) -> dict[str, str]:
    with open(path) as f:
        raw = json.load(f)
    return {
        k: norm(" ".join(v.get("text", [])))
        for k, v in raw.items()
        if norm(" ".join(v.get("text", [])))
    }


def load_qa(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ── Ground truth (identical to eval_retrieval.py) ────────────────────────────

def find_gt_section(answer: str, corpus: dict[str, str]) -> Optional[str]:
    ans = norm(answer)
    for length in (80, 60, 40):
        snippet = ans[:length]
        if not snippet:
            continue
        for sec_id, text in corpus.items():
            if snippet in text:
                return sec_id
    return None


def _build_section_chunks(corpus: dict[str, str]):
    """Return {sec_id: [Chunk, ...]} using ragcore's exact chunker/config."""
    from mimamsa.chunker.recursive import RecursiveTextChunker
    from mimamsa.config import MimamsaConfig
    config  = MimamsaConfig.from_env()
    chunker = RecursiveTextChunker(chunk_size=config.chunk_size, chunk_overlap=config.chunk_overlap)
    result: dict[str, list] = {}
    for sec_id, text in corpus.items():
        result[sec_id] = chunker.chunk(text, {"id": sec_id, "path": sec_id, "source": "eval"})
    return result


def answer_in_any_chunk(answer: str, chunks: list) -> bool:
    ans = norm(answer)
    for c in chunks:
        for length in (80, 60, 40):
            snippet = ans[:length]
            if snippet and snippet in norm(c.text):
                return True
    return False


# ── Metrics (identical to eval_retrieval.py) ─────────────────────────────────

def recall_at_k(retrieved: list[str], relevant: set[str], k: int = 5) -> float:
    return 1.0 if any(r in relevant for r in retrieved[:k]) else 0.0


def precision_at_k(retrieved: list[str], relevant: set[str], k: int = 5) -> float:
    return sum(1 for r in retrieved[:k] if r in relevant) / k


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    for i, r in enumerate(retrieved):
        if r in relevant:
            return 1.0 / (i + 1)
    return 0.0


# ── Khoj API helpers ──────────────────────────────────────────────────────────

def _headers() -> dict:
    if API_KEY:
        return {"Authorization": f"Bearer {API_KEY}"}
    return {}


def check_ready() -> bool:
    try:
        r = requests.get(f"{BASE_URL}/api/health", headers=_headers(), timeout=5)
        return r.status_code in (200, 401)
    except Exception:
        return False


def ingest_batch(files: list[tuple[str, str]]) -> bool:
    """Upload a batch of (filename, text) tuples via PATCH /api/content."""
    multipart = [
        ("files", (fname, text.encode("utf-8"), "text/plain"))
        for fname, text in files
    ]
    try:
        r = requests.patch(
            f"{BASE_URL}/api/content",
            files=multipart,
            headers=_headers(),
            timeout=120,
        )
        if not r.ok:
            print(f"\n  Upload error {r.status_code}: {r.text[:300]}")
        return r.ok
    except Exception as e:
        print(f"\n  Upload exception: {e}")
        return False


def ingest_corpus(corpus: dict[str, str], prefix: str, label: str) -> int:
    items = [(f"{prefix}{sec_id}.txt", text) for sec_id, text in corpus.items()]
    total = len(items)
    ok = 0
    for i in range(0, total, UPLOAD_BATCH):
        batch = items[i : i + UPLOAD_BATCH]
        if ingest_batch(batch):
            ok += len(batch)
        done = min(i + UPLOAD_BATCH, total)
        print(f"  {label}: {done}/{total} sections uploaded", end="\r", flush=True)
    print(f"  {label}: {total}/{total} done ({ok} ok)    ")
    return ok


def search_khoj(query: str, inspect: bool = False) -> list[dict]:
    """
    Query Khoj and return a list of hit dicts in rank order:
      {"entry": str, "section_id": str, "score": float}

    `entry`      — the chunk text Khoj returned (used for answer-text matching)
    `section_id` — stem of the uploaded filename (e.g. 's10__section_145')
    `score`      — similarity score from Khoj
    """
    params = {"q": query, "n": SEARCH_TOP_K, "t": "plaintext"}
    try:
        r = requests.get(
            f"{BASE_URL}/api/search",
            params=params,
            headers=_headers(),
            timeout=15,
        )
        r.raise_for_status()
        raw = r.json()

        if inspect:
            print(f"\n[INSPECT] raw Khoj response for: '{query}'")
            print(json.dumps(raw[:2] if isinstance(raw, list) else raw, indent=2))
            print()

        hits = raw if isinstance(raw, list) else raw.get("results", raw.get("hits", []))

        results = []
        for hit in hits:
            additional = hit.get("additional") or {}
            file_path  = additional.get("file", "")
            section_id = Path(file_path).stem if file_path else ""
            results.append({
                "entry":      hit.get("entry", ""),
                "section_id": section_id,
                "score":      hit.get("score", 0.0),
            })
        return results
    except Exception as e:
        print(f"  search error for '{query}': {e}")
        return []


# ── Entry-text matching (apples-to-apples with Mimamsa chunk-level GT) ────────

def answer_in_entry(answer: str, entry: str) -> bool:
    """True if the chunk entry text contains the answer snippet."""
    ans_norm   = norm(answer)
    entry_norm = norm(entry)
    for length in (80, 60, 40):
        snippet = ans_norm[:length]
        if snippet and snippet in entry_norm:
            return True
    return False


# ── Eval pass ─────────────────────────────────────────────────────────────────

def run_pass(
    qa_rows: list[dict],
    corpus: dict[str, str],
    section_chunks: dict[str, list],
    inspect_first: bool = False,
) -> dict:
    r5s, p5s, rrs = [], [], []
    excluded_no_section = 0
    excluded_boundary   = 0
    failures      = []
    first         = True
    reranker_seen = False

    for row in qa_rows:
        answer   = row["answer"].strip()
        question = row["question"].strip()

        gt_sec = find_gt_section(answer, corpus)
        if gt_sec is None:
            excluded_no_section += 1
            continue

        if not answer_in_any_chunk(answer, section_chunks.get(gt_sec, [])):
            excluded_boundary += 1
            continue

        hits = search_khoj(question, inspect=(inspect_first and first))
        first = False

        # Chunk-level GT via entry text: a hit if any returned chunk contains
        # the answer — equivalent to Mimamsa's chunk ID matching.
        top5 = hits[:5]
        r5 = 1.0 if any(answer_in_entry(answer, h["entry"]) for h in top5) else 0.0
        p5 = sum(1 for h in top5 if answer_in_entry(answer, h["entry"])) / 5
        rr = 0.0
        for i, h in enumerate(hits):
            if answer_in_entry(answer, h["entry"]):
                rr = 1.0 / (i + 1)
                break

        r5s.append(r5)
        p5s.append(p5)
        rrs.append(rr)

        if r5 == 0.0:
            failures.append(question)

        if any(h.get("cross_score") is not None for h in hits):
            reranker_seen = True

    n = len(r5s)
    return {
        "n_eval":               n,
        "excluded_no_section":  excluded_no_section,
        "excluded_boundary":    excluded_boundary,
        "recall_5":    sum(r5s) / n if n else 0.0,
        "precision_5": sum(p5s) / n if n else 0.0,
        "mrr":         sum(rrs) / n if n else 0.0,
        "failures":    failures,
        "reranker_seen": reranker_seen,
    }


# ── GT coverage analysis ──────────────────────────────────────────────────────

def analyze_gt(s10_corpus, s10_qa, tv_corpus, tv_qa):
    print("\n=== GROUND TRUTH COVERAGE ===\n")
    print("Building chunk index (uses ragcore chunker)...")
    s10_chunks = _build_section_chunks(s10_corpus)
    tv_chunks  = _build_section_chunks(tv_corpus)

    for label, qa, corpus, sec_chunks in [
        ("S10",      s10_qa, s10_corpus, s10_chunks),
        ("Smart TV", tv_qa,  tv_corpus,  tv_chunks),
    ]:
        usable = no_sec = boundary = 0
        for row in qa:
            ans = row["answer"].strip()
            gt  = find_gt_section(ans, corpus)
            if gt is None:
                no_sec += 1
            elif not answer_in_any_chunk(ans, sec_chunks.get(gt, [])):
                boundary += 1
            else:
                usable += 1
        total = len(qa)
        print(f"  {label}: {total} questions")
        print(f"    Usable:                    {usable}/{total}")
        print(f"    Excluded — no GT section:  {no_sec}/{total}")
        print(f"    Excluded — spans boundary: {boundary}/{total}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Khoj retrieval on EManual benchmark"
    )
    parser.add_argument("--analyze-gt",  action="store_true",
                        help="Show GT coverage only (no Khoj needed)")
    parser.add_argument("--skip-ingest", action="store_true",
                        help="Skip corpus upload (already in Khoj from previous run)")
    parser.add_argument("--ingest-only", action="store_true",
                        help="Upload corpus then exit without running eval")
    parser.add_argument("--inspect",     action="store_true",
                        help="Print raw Khoj response for first search query (debug)")
    args = parser.parse_args()

    print("Loading corpora and QA pairs...")
    s10_corpus = load_corpus(DATA_DIR / "s10_manual_corpus.json")
    tv_corpus  = load_corpus(DATA_DIR / "smart_tv_manual_corpus.json")
    s10_qa     = load_qa(DATA_DIR / "s10_qa.csv")
    tv_qa      = load_qa(DATA_DIR / "smart_tv_qa.csv")

    if args.analyze_gt:
        analyze_gt(s10_corpus, s10_qa, tv_corpus, tv_qa)
        return

    # ── Khoj connectivity check ───────────────────────────────────────────────
    if not check_ready():
        print(
            f"\nERROR: Khoj not reachable at {BASE_URL}\n\n"
            "  Start Khoj:\n"
            "    cd khoj && docker compose up -d\n"
            "    docker compose logs -f server   # wait for 'Khoj is ready'\n\n"
            "  Then set env vars if needed:\n"
            "    export KHOJ_BASE_URL=http://localhost:42110\n"
            "    export KHOJ_API_KEY=your-api-token\n"
        )
        sys.exit(1)

    print(f"Khoj reachable at {BASE_URL}")

    # ── Corpus ingestion ──────────────────────────────────────────────────────
    if not args.skip_ingest:
        total = len(s10_corpus) + len(tv_corpus)
        print(f"\nIngesting {total} sections ({len(s10_corpus)} S10 + {len(tv_corpus)} TV)...")
        ingest_corpus(s10_corpus, "s10__", "S10")
        ingest_corpus(tv_corpus,  "tv__",  "Smart TV")
        # Give Khoj a moment to finish background indexing if any
        time.sleep(2)
        print()

    if args.ingest_only:
        print("Ingestion complete. Re-run without --ingest-only to run eval.")
        return

    # ── Pre-build section chunks (for same exclusion rules as eval_retrieval.py) ─
    print("Building chunk index for GT exclusion check...")
    s10_sec_chunks = _build_section_chunks(s10_corpus)
    tv_sec_chunks  = _build_section_chunks(tv_corpus)

    # ── Eval queries ──────────────────────────────────────────────────────────
    print(f"Running {len(s10_qa)+len(tv_qa)} queries against Khoj...\n")
    r_s10 = run_pass(s10_qa, s10_corpus, s10_sec_chunks, inspect_first=args.inspect)
    r_tv  = run_pass(tv_qa,  tv_corpus,  tv_sec_chunks,  inspect_first=False)

    # ── Combine across devices ────────────────────────────────────────────────
    n_total   = r_s10["n_eval"] + r_tv["n_eval"]
    n_excl    = (r_s10["excluded_no_section"] + r_s10["excluded_boundary"] +
                 r_tv["excluded_no_section"]  + r_tv["excluded_boundary"])
    excl_nosec = r_s10["excluded_no_section"] + r_tv["excluded_no_section"]
    excl_bound = r_s10["excluded_boundary"]   + r_tv["excluded_boundary"]
    wa = r_s10["n_eval"] / n_total if n_total else 0
    wb = r_tv["n_eval"]  / n_total if n_total else 0
    r  = {
        "recall_5":    wa * r_s10["recall_5"]    + wb * r_tv["recall_5"],
        "precision_5": wa * r_s10["precision_5"] + wb * r_tv["precision_5"],
        "mrr":         wa * r_s10["mrr"]         + wb * r_tv["mrr"],
        "failures":    r_s10["failures"] + r_tv["failures"],
    }

    # ── Print ─────────────────────────────────────────────────────────────────
    print(f"""
System:               Khoj (thenlper/gte-small + mxbai-rerank-xsmall-v1)
GT method:            chunk-level via entry text (answer substring in returned chunk)
Corpus:               {len(s10_corpus)} S10 sections + {len(tv_corpus)} TV sections
Eval questions:       {n_total} (after excluding {n_excl})
Excluded:             {n_excl} (no GT section: {excl_nosec}, spans boundary: {excl_bound})

--- Khoj retrieval (top-{SEARCH_TOP_K}) ---
Recall@5:             {r['recall_5']:.2f}
Precision@5:          {r['precision_5']:.2f}
MRR:                  {r['mrr']:.2f}

--- Mimamsa baseline (eval_retrieval.py, same chunk-level GT, same 73 questions) ---
  No-reranker  → R@5=0.59  P@5=0.12  MRR=0.42
  bge-reranker → R@5=0.67  P@5=0.13  MRR=0.56

--- Failure analysis ---
Total failures (Recall@5 = 0):  {len(r['failures'])}
Sample failure questions: {r['failures'][:5]}
""")

    print("--- Per-device breakdown ---")
    for label, dev in [("S10", r_s10), ("Smart TV", r_tv)]:
        print(f"\n  {label} ({dev['n_eval']} eval questions):")
        print(f"    Khoj → R@5={dev['recall_5']:.2f}  P@5={dev['precision_5']:.2f}  MRR={dev['mrr']:.2f}")
        print(f"    Excluded: no_section={dev['excluded_no_section']}  boundary={dev['excluded_boundary']}")

    # ── Persist results ───────────────────────────────────────────────────────
    reranker_active = r_s10["reranker_seen"] or r_tv["reranker_seen"]
    save_result({
        "system":          "khoj",
        "run_label":       "with-reranker" if reranker_active else "vector-only",
        "embedding_model": "thenlper/gte-small",
        "reranker":        "mxbai-rerank-xsmall-v1" if reranker_active else "none (cross-score=null)",
        "gt_method":       "chunk-level (answer substring in entry text)",
        "n_eval":          n_total,
        "excluded":        n_excl,
        "overall": {
            "recall_5":    round(r["recall_5"],    4),
            "precision_5": round(r["precision_5"], 4),
            "mrr":         round(r["mrr"],         4),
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
