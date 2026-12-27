"""
Ohara eval harness: index a dataset with the real ingest pipeline, then ask every question
through the real query path (routing, retrieval, reranking, thresholds) and score what
would be put in front of the LLM.

    python -m evals.run_eval                          # all datasets, retrieval only
    python -m evals.run_eval --label "small-chunks"   # tag the run in results.jsonl

    # answer quality: same retrieved context, several models, one judge
    python -m evals.run_eval --dataset personal_in \
        --llm ollama:llama3.2:3b --llm openrouter:qwen/qwen3.5-9b \
        --judge openrouter:anthropic/claude-opus-5.5

Model specs are documented in evals/llms.py. --generate adds the server's configured LLM.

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

from concurrent.futures import ThreadPoolExecutor

from evals.controls import ControlFailure, check_dataset, check_judge, check_scoring
from evals.datasets import (EVALS_DIR, REPO_ROOT, Dataset, Question, fingerprint, load_emanual,
                            load_personal_in)
from evals.judge import judge as judge_answer
from evals.llms import build_eval_llm, is_local
from evals.metrics import (BUDGETS, aggregate, aggregate_generation, answer_end_token, disagrees,
                           doc_rank)
from evals.values import check_value

RESULTS_FILE = EVALS_DIR / "results.jsonl"
RUNS_DIR = EVALS_DIR / "runs"
HARNESS_VERSION = 3   # 3: corrected gold labels and answer matching (evals/README.md, "Harness versions")


def _git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return ""


def _code_dirty() -> bool:
    """Uncommitted changes, ignoring the results log that every run appends to."""
    out = _git("status", "--porcelain", "--", ".", ":(exclude)evals/results.jsonl")
    return bool(out)


def require_recordable() -> None:
    """A recorded score must be traceable to the exact code that produced it."""
    if not _git("rev-parse", "HEAD"):
        raise ControlFailure("STOPPED: no git commit to record the scores against")
    if _code_dirty():
        raise ControlFailure("STOPPED: uncommitted changes. Commit them first, or use --limit for a "
                             "test run that is not saved.\n" + _git("status", "--short"))


def check_ingest(ds: Dataset, errors: list, indexed_names: set[str]) -> None:
    """Every document loaded, and every question's answer is somewhere in the index."""
    bad = [f"{Path(p).name}: {e}" for p, e in errors]
    bad += [f"{q.id}: none of its documents was indexed ({', '.join(q.gold_docs)})"
            for q in ds.questions if not indexed_names & set(q.gold_docs)]
    if bad:
        raise ControlFailure(f"STOPPED: {ds.name} was not fully indexed ({len(bad)} problems)\n  "
                             + "\n  ".join(bad[:10]))


ATTEMPTS = 3


def with_retries(call):
    """The call's result, trying again after any failure; the last failure is raised."""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return call()
        except Exception:
            if attempt == ATTEMPTS:
                raise
            time.sleep(2 ** attempt)


def grade_answer(jllm, q: Question, answer: str) -> dict:
    """The judge's verdict; an unreadable reply is asked for again. Never raises."""
    def ask() -> dict:
        out = judge_answer(jllm, q.question, q.reference, answer)
        if out["verdict"] == "error":
            raise ValueError(out["reason"])
        return out
    try:
        return with_retries(ask)
    except Exception as e:
        return {"verdict": "error", "reason": f"{type(e).__name__}: {e}"[:300]}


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
    """A fixed ruler for every run: bge-reranker-base tokens, whatever reranker is configured."""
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


def evaluate_question(q: Question, qp, count_tokens) -> tuple[dict, str, list]:
    t0 = time.perf_counter()
    query_type, ctx = qp.retrieve_context(q.question)
    retrieval_ms = (time.perf_counter() - t0) * 1000

    names = [Path(c.chunk.metadata.get("source_path", "")).name for c in ctx]
    texts = [c.chunk.text for c in ctx]

    # Before reranking: is the gold document anywhere in the 20 vector candidates?
    vec = qp.retrieval.store.search(qp.retrieval.embedder.embed_query(q.question), top_k=20)
    vec_names = [Path(c.chunk.metadata.get("source_path", "")).name for c in vec]

    # What the reranker was given: the vector hits, plus the keyword hits if they are on
    from ohara.pipeline.query import STRATEGIES, STRATEGIES_SMALL2BIG
    strategies = STRATEGIES if qp.retrieval.read_units is None else STRATEGIES_SMALL2BIG
    strategy = strategies.get(query_type, strategies["lookup"])
    cand = qp.retrieval.candidates(q.question, strategy["top_k_retrieve"])
    cand_names = [Path(c.chunk.metadata.get("source_path", "")).name for c in cand]

    row = {
        "id": q.id,
        "group": q.group,
        "question": q.question,
        "gold_docs": q.gold_docs,
        "weak": q.weak,
        "ambiguous": q.ambiguous,
        "query_type": query_type,
        "retrieval_ms": round(retrieval_ms, 1),
        "doc_rank": doc_rank(names, q.gold_docs),
        "doc_rank_vector": doc_rank(vec_names, q.gold_docs),
        "doc_in_candidates": doc_rank(cand_names, q.gold_docs) is not None,
        "n_candidates": len(cand),
        "answer_end_token": answer_end_token(texts, q.needles, count_tokens,
                                             [n in q.gold_docs for n in names]),
        "context_tokens": sum(count_tokens(t) for t in texts),
        "context": [
            {"doc": n, "chunk_type": c.chunk.metadata.get("chunk_type"),
             "tokens": count_tokens(c.chunk.text), "rerank": round(c.rerank_score, 3),
             "vector": round(c.vector_score, 3)}
            for n, c in zip(names, ctx)
        ],
    }
    return row, query_type, ctx


def _answer_pipeline(qp, spec: str, config):
    """A query pipeline sharing qp's retrieval but answering with the model in spec."""
    from ohara import build_llm
    from ohara.memory.in_memory import InMemoryConversationMemory
    from ohara.pipeline.query import QueryPipeline
    from ohara.prompt.builder import PromptBuilder
    from ohara.codegen.generator import TableCodeGenerator

    llm = build_llm(config) if spec == "server" else build_eval_llm(spec)
    llm.strict = True   # a cut-off answer is a failed call, not an answer to grade
    return QueryPipeline(retrieval=qp.retrieval, memory=InMemoryConversationMemory(),
                         prompt_builder=PromptBuilder(), llm=llm,
                         code_gen=TableCodeGenerator(llm=llm))


def generate_answers(ds: Dataset, rows, contexts, qp, config, specs, judge_spec, workers) -> None:
    """Fill row["gen"][spec] for every model: answer, latency, value check, judge verdict."""
    value_check = has_values(ds)
    by_id = {q.id: q for q in ds.questions}
    for row in rows:
        row["gen"] = {}

    jllm = build_eval_llm(judge_spec) if judge_spec else None
    judge_workers = parallel(judge_spec, workers) if judge_spec else 1
    if jllm:   # before any answer is paid for
        with ThreadPoolExecutor(judge_workers) as pool:
            n = check_judge(ds, lambda q, answer: grade_answer(jllm, q, answer), pool.map)
        print(f"   judge passed {n} answers with known grades", flush=True)

    for spec in specs:
        amp = _answer_pipeline(qp, spec, config)

        def one(i: int) -> None:
            row, (query_type, ctx) = rows[i], contexts[i]
            q = by_id[row["id"]]
            g: dict = {}

            def answer() -> tuple[str, float]:
                t0 = time.perf_counter()   # per attempt: retries are not the model's latency
                text = amp.generate_answer(q.question, query_type, ctx, f"eval-{q.id}")
                return text, round(time.perf_counter() - t0, 2)

            try:
                g["answer"], g["answer_s"] = with_retries(answer)
            except Exception as e:   # kept, and the model's result is marked incomplete
                g["error"] = f"{type(e).__name__}: {e}"[:300]
            if "answer" in g and value_check and not q.weak:
                g["value"] = check_value(g["answer"], q.needles, q.question)
            row["gen"][spec] = g

        n_workers = parallel(spec, workers)
        print(f"   generating with {spec} ({n_workers} parallel)", flush=True)
        with ThreadPoolExecutor(n_workers) as pool:
            list(pool.map(one, range(len(rows))))
        errs = sum(1 for r in rows if r["gen"][spec].get("error"))
        if errs:
            print(f"   {errs} errors, e.g. {next(r['gen'][spec]['error'] for r in rows if r['gen'][spec].get('error'))}")

    if not jllm:
        return
    jobs = [(r, spec) for r in rows for spec in specs if "answer" in r["gen"][spec]]
    print(f"   judging {len(jobs)} answers with {judge_spec}", flush=True)

    def grade(job) -> None:
        row, spec = job
        q = by_id[row["id"]]
        g = row["gen"][spec]
        g.update(grade_answer(jllm, q, g["answer"]))
        g["disagrees"] = disagrees(g)

    with ThreadPoolExecutor(judge_workers) as pool:
        list(pool.map(grade, jobs))


def parallel(spec: str, workers: int) -> int:
    """Local models answer one at a time; cloud models in parallel."""
    return 1 if spec == "server" or is_local(spec) else workers


def has_values(ds: Dataset) -> bool:
    """emanual answers are paragraphs: there is no single value to look for."""
    return ds.name != "emanual"


def run_dataset(ds: Dataset, specs: list[str], judge_spec: str | None, label: str, work: Path,
                workers: int = 8, limit: int | None = None) -> dict:
    """Index ds and score its questions; with `limit`, only the first few and nothing is recorded."""
    from ohara.config import SUPPORTED_EXTENSIONS, OharaConfig
    from ohara.sources.local import LocalFileSystemSource

    if specs and ds.name == "emanual" and not judge_spec:
        print("   note: generation skipped for emanual: its answers are paragraphs, so they need "
              "--judge")
        specs = []

    check_scoring(ds, has_values(ds))
    config = OharaConfig.from_env()
    config.chroma_persist_dir = str(work / f"{ds.name}_chroma")
    config.sqlite_path = str(work / f"{ds.name}.db")

    questions = ds.questions[:limit]

    # Stamp the code as it is when the run starts; a commit during the run must not count
    commit, dirty = _git("rev-parse", "--short", "HEAD"), _code_dirty()

    print(f"\n== {ds.name}: {len(questions)} questions"
          + (f", {len(ds.excluded)} excluded" if ds.excluded else ""), flush=True)
    qp, make_ingestion = build_pipelines(config)
    count_tokens = _token_counter()

    t0 = time.perf_counter()
    stats = make_ingestion(LocalFileSystemSource(str(ds.docs_dir), SUPPORTED_EXTENSIONS)).run()
    ingest_s = time.perf_counter() - t0
    stored = qp.retrieval.store.collection.get(include=["metadatas"])
    n_chunks = len(stored["ids"])
    check_ingest(ds, stats.errors, {Path(m.get("source_path", "")).name for m in stored["metadatas"]})
    print(f"   ingested {stats.indexed} docs -> {n_chunks} chunks in {ingest_s:.1f}s", flush=True)

    qp.retrieve_context("warm up the embedder and reranker")   # keep model load out of timings

    rows, contexts = [], []
    for i, q in enumerate(questions, 1):
        row, query_type, ctx = evaluate_question(q, qp, count_tokens)
        rows.append(row)
        contexts.append((query_type, ctx))
        if i % 10 == 0 or i == len(questions):
            print(f"   {i}/{len(questions)}", flush=True)

    if specs:
        generate_answers(ds, rows, contexts, qp, config, specs, judge_spec, workers)

    groups = sorted({r["group"] for r in rows})
    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "harness": HARNESS_VERSION,
        "system": "ohara",
        "dataset": ds.name,
        "dataset_hash": fingerprint(ds),
        "run_label": label,
        "git_commit": commit,
        "git_dirty": dirty,
        "machine": _machine(),
        "config": {
            k: v for k, v in dataclasses.asdict(config).items()
            if not k.endswith("api_key") and k not in ("chroma_persist_dir", "sqlite_path",
                                                      "docs_dirs", "server_host", "server_port")
        },
        "reranker": {"model": config.reranker_model,
                     "max_length": getattr(getattr(qp.retrieval.reranker, "model", None), "max_length", None)},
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
    if specs:
        unamb = [r for r in rows if not r["ambiguous"]]
        summary["generation"] = {
            "judge": judge_spec,
            "models": {
                spec: {
                    "overall": aggregate_generation(rows, spec, bool(judge_spec)),
                    **({"unambiguous": aggregate_generation(unamb, spec, bool(judge_spec))} if len(unamb) < len(rows) else {}),
                }
                for spec in specs
            },
        }

    RUNS_DIR.mkdir(exist_ok=True)
    stamp = summary["timestamp"].replace(":", "").replace("+0000", "Z")
    detail = RUNS_DIR / f"{stamp}_{ds.name}{'_' + label if label else ''}.jsonl"
    with open(detail, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if not limit:
        with open(RESULTS_FILE, "a") as f:
            f.write(json.dumps(summary, ensure_ascii=False) + "\n")
    summary["_detail_file"] = str(detail)
    return summary


def print_summary(s: dict) -> None:
    o = s["overall"]
    cols = ["n", "doc_recall@1", "doc_recall@5", "doc_mrr", "doc_recall@20_vector", "doc_recall_candidates",
            "answer_in_context", *[f"answer_hit@{b}" for b in BUDGETS],
            "context_tokens_p50", "retrieval_ms_p50", "retrieval_ms_p95"]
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
    gen = s.get("generation")
    if gen:
        slice_name = "unambiguous" if any("unambiguous" in m for m in gen["models"].values()) else "overall"
        print(f"\nanswer quality ({slice_name} questions; judge: {gen['judge'] or 'none'})")
        gcols = ["judge_score", "correct", "partial", "incorrect", "no_answer", "value_hit",
                 "value_unclear", "disagreements", "answer_s_p50"]
        print(f"{'model':<44}" + "".join(f"{c[:11]:>12}" for c in gcols))
        for spec, m in gen["models"].items():
            mm = m.get(slice_name, m["overall"])
            print(f"{spec[:44]:<44}" + "".join(f"{str(mm.get(c)):>12}" for c in gcols))
            if not mm["complete"]:
                print(f"  INCOMPLETE: {mm['errors']} answers and {mm['judge_errors']} grades failed, so no "
                      f"score; it would be between {mm.get('judge_score_range')}")
    print(f"per-question detail: {s['_detail_file']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["personal_in", "emanual", "all"], default="all")
    ap.add_argument("--generate", action="store_true",
                    help="also answer with the server's configured LLM (slow on small machines)")
    ap.add_argument("--llm", action="append", default=[], metavar="SPEC",
                    help="answer with this model too; repeatable (see evals/llms.py)")
    ap.add_argument("--judge", metavar="SPEC", help="grade answers against the reference with this model")
    ap.add_argument("--workers", type=int, default=8, help="parallel calls per cloud model")
    ap.add_argument("--label", default="", help="free-text tag stored with the run")
    ap.add_argument("--limit", type=int, help="first N questions only; a smoke test, not saved to results.jsonl")
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING)
    if not args.limit:
        require_recordable()
    specs = (["server"] if args.generate else []) + args.llm
    for spec in specs + ([args.judge] if args.judge else []):
        if spec != "server":
            build_eval_llm(spec)   # fail on a bad spec or missing key before indexing anything
    with tempfile.TemporaryDirectory(prefix="ohara-eval-") as tmp:
        work = Path(tmp)
        datasets = []
        if args.dataset in ("personal_in", "all"):
            datasets.append(load_personal_in())
        if args.dataset in ("emanual", "all"):
            datasets.append(load_emanual(work))
        for ds in datasets:
            check_dataset(ds)
        for ds in datasets:
            print_summary(run_dataset(ds, specs, args.judge, args.label, work, args.workers,
                                      args.limit))


if __name__ == "__main__":
    sys.exit(main())
