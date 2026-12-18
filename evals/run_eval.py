"""
Ohara eval harness: index a dataset with the real ingest pipeline, then ask every question
through the real query path (routing, retrieval, reranking, thresholds) and score what
would be put in front of the LLM.

    python -m evals.run_eval                          # all datasets, retrieval only
    python -m evals.run_eval --dataset personal_in --generate   # also run the LLM
    python -m evals.run_eval --label "small-chunks"   # tag the run in results.jsonl

Configuration comes from the usual OHARA_* env vars (Ollama URL, models, chunk sizes),
so the same command measures a laptop or a GPU box. Each run appends one summary line
per dataset to evals/results.jsonl and writes per-question detail to evals/runs/.
Metrics are explained in evals/metrics.py.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import platform
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from evals.datasets import EVALS_DIR, REPO_ROOT, Dataset, Question, load_emanual, load_personal_in
from evals.metrics import BUDGETS, aggregate, answer_end_token, doc_rank, find_needle

RESULTS_FILE = EVALS_DIR / "results.jsonl"
RUNS_DIR = EVALS_DIR / "runs"
HARNESS_VERSION = 2


def _git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return ""


def _machine() -> dict:
    ram_gb = None
    try:
        ram_gb = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30)
    except (ValueError, OSError, AttributeError):
        pass
    gpu = ""
    try:
        gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True, timeout=5
        ).strip()
    except Exception:
        pass
    return {
        "platform": platform.platform(terse=True),
        "cpu": platform.processor() or platform.machine(),
        "ram_gb": ram_gb,
        "local_gpu": gpu or None,
    }


def _token_counter():
    """Count tokens with the reranker's tokenizer: the 512-token limit that matters is the reranker's."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("BAAI/bge-reranker-base")
    tok.model_max_length = 10**9   # we only count; silence the >512 warning
    return lambda text: len(tok(text, add_special_tokens=False)["input_ids"])


def build_pipelines(config):
    """Ingest + query pipelines exactly as the server builds them, on throwaway storage."""
    from ohara import build_ingestion_pipeline, build_query_pipeline
    qp = build_query_pipeline(config)
    return qp, lambda source: build_ingestion_pipeline(
        config, source=source,
        embedder=qp.retrieval.embedder, store=qp.retrieval.store,
    )


def evaluate_question(q: Question, qp, count_tokens, generate: bool) -> dict:
    t0 = time.perf_counter()
    query_type, ctx = qp.retrieve_context(q.question)
    retrieval_ms = (time.perf_counter() - t0) * 1000

    names = [Path(c.chunk.metadata.get("source_path", "")).name for c in ctx]
    texts = [c.chunk.text for c in ctx]

    # Before reranking: is the gold document anywhere in the 20 vector candidates?
    vec = qp.retrieval.store.search(qp.retrieval.embedder.embed([q.question])[0], top_k=20)
    vec_names = [Path(c.chunk.metadata.get("source_path", "")).name for c in vec]

    row = {
        "id": q.id,
        "group": q.group,
        "question": q.question,
        "gold_doc": q.gold_doc,
        "weak": q.weak,
        "ambiguous": q.ambiguous,
        "query_type": query_type,
        "retrieval_ms": round(retrieval_ms, 1),
        "doc_rank": doc_rank(names, q.gold_doc),
        "doc_rank_vector": doc_rank(vec_names, q.gold_doc),
        "answer_end_token": answer_end_token(texts, q.needles, count_tokens),
        "context_tokens": sum(count_tokens(t) for t in texts),
        "context": [
            {"doc": n, "chunk_type": c.chunk.metadata.get("chunk_type"),
             "tokens": count_tokens(c.chunk.text), "rerank": round(c.rerank_score, 3),
             "vector": round(c.vector_score, 3)}
            for n, c in zip(names, ctx)
        ],
    }
    if generate:
        t0 = time.perf_counter()
        result = qp.query(q.question, conversation_id=f"eval-{q.id}-{time.time_ns()}")
        row["answer_s"] = round(time.perf_counter() - t0, 2)
        row["answer"] = result.answer
        row["answer_correct"] = find_needle(result.answer, q.needles) is not None
    return row


def run_dataset(ds: Dataset, generate: bool, label: str, work: Path) -> dict:
    from ohara.config import SUPPORTED_EXTENSIONS, OharaConfig
    from ohara.sources.local import LocalFileSystemSource

    if generate and ds.name == "emanual":
        print("   note: --generate skipped for emanual (answers are paragraphs; exact-match scoring "
              "would be meaningless)")
        generate = False

    config = OharaConfig.from_env()
    config.chroma_persist_dir = str(work / f"{ds.name}_chroma")
    config.sqlite_path = str(work / f"{ds.name}.db")

    print(f"\n== {ds.name}: {len(ds.questions)} questions"
          + (f", {len(ds.excluded)} excluded" if ds.excluded else ""), flush=True)
    qp, make_ingestion = build_pipelines(config)
    count_tokens = _token_counter()

    t0 = time.perf_counter()
    stats = make_ingestion(LocalFileSystemSource(str(ds.docs_dir), SUPPORTED_EXTENSIONS)).run()
    ingest_s = time.perf_counter() - t0
    n_chunks = len(qp.retrieval.store.collection.get(include=[])["ids"])
    print(f"   ingested {stats.indexed} docs -> {n_chunks} chunks in {ingest_s:.1f}s"
          + (f" ({len(stats.errors)} errors)" if stats.errors else ""), flush=True)

    qp.retrieve_context("warm up the embedder and reranker")   # keep model load out of timings

    rows = []
    for i, q in enumerate(ds.questions, 1):
        rows.append(evaluate_question(q, qp, count_tokens, generate))
        if i % 10 == 0 or i == len(ds.questions):
            print(f"   {i}/{len(ds.questions)}", flush=True)

    groups = sorted({r["group"] for r in rows})
    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "harness": HARNESS_VERSION,
        "system": "ohara",
        "dataset": ds.name,
        "run_label": label,
        "git_commit": _git("rev-parse", "--short", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "machine": _machine(),
        "config": {
            k: v for k, v in dataclasses.asdict(config).items()
            if not k.endswith("api_key") and k not in ("chroma_persist_dir", "sqlite_path",
                                                      "docs_dirs", "server_host", "server_port")
        },
        "reranker": "BAAI/bge-reranker-base",
        "generate": generate,
        "ingest": {
            "docs": stats.indexed, "chunks": n_chunks, "seconds": round(ingest_s, 1),
            "errors": [{"path": Path(p).name, "error": e} for p, e in stats.errors],
        },
        "excluded": ds.excluded,
        "overall": aggregate(rows),
        "groups": {g: aggregate([r for r in rows if r["group"] == g]) for g in groups},
        **({"unambiguous": aggregate([r for r in rows if not r["ambiguous"]])}
           if any(r["ambiguous"] for r in rows) else {}),
    }

    RUNS_DIR.mkdir(exist_ok=True)
    stamp = summary["timestamp"].replace(":", "").replace("+0000", "Z")
    detail = RUNS_DIR / f"{stamp}_{ds.name}{'_' + label if label else ''}.jsonl"
    with open(detail, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(RESULTS_FILE, "a") as f:
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")
    summary["_detail_file"] = str(detail)
    return summary


def print_summary(s: dict) -> None:
    o = s["overall"]
    cols = ["n", "doc_recall@1", "doc_recall@5", "doc_mrr", "doc_recall@20_vector",
            "answer_in_context", *[f"answer_hit@{b}" for b in BUDGETS],
            "context_tokens_p50", "retrieval_ms_p50", "retrieval_ms_p95"]
    if "answer_accuracy" in o:
        cols += ["answer_accuracy", "answer_s_p50", "answer_s_p95"]
    rows = [("overall", o)]
    if "unambiguous" in s:
        rows.append(("unambiguous", s["unambiguous"]))
    rows += list(s["groups"].items())
    width = max(len(c) for c in cols) + 2
    print(f"\n{s['dataset']}  (commit {s['git_commit']}{'+dirty' if s['git_dirty'] else ''},"
          f" answer metrics over {o['n_answer_scored']} questions with locatable answers)")
    print(" " * width + "".join(f"{name:>12}" for name, _ in rows))
    for c in cols:
        print(f"{c:<{width}}" + "".join(f"{str(m.get(c)):>12}" for _, m in rows))
    print(f"per-question detail: {s['_detail_file']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["personal_in", "emanual", "all"], default="all")
    ap.add_argument("--generate", action="store_true",
                    help="also run the LLM and score answers (slow on small machines)")
    ap.add_argument("--label", default="", help="free-text tag stored with the run")
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING)
    with tempfile.TemporaryDirectory(prefix="ohara-eval-") as tmp:
        work = Path(tmp)
        datasets = []
        if args.dataset in ("personal_in", "all"):
            datasets.append(load_personal_in())
        if args.dataset in ("emanual", "all"):
            datasets.append(load_emanual(work))
        for ds in datasets:
            print_summary(run_dataset(ds, args.generate, args.label, work))


if __name__ == "__main__":
    sys.exit(main())
