#!/usr/bin/env python3
"""
Show saved eval runs from evals/results.jsonl.

    python -m evals.show_results                 # all runs
    python -m evals.show_results --last 5
    python -m evals.show_results --dataset personal_in

Runs of evals/run_eval.py (harness v2 and later) go through the real ingest and query
pipeline. Only the newest harness version is shown: v3 corrected the gold labels, so its
scores are not comparable with v2 (--all lists both).
Harness v1 runs (May 2026, eval_retrieval.py / eval_khoj.py) used a standalone chunker
and dropped questions whose answer crossed a chunk boundary. They are listed separately
and are not comparable with v2 numbers.
"""
import argparse
import json
from pathlib import Path

RESULTS_LOG = Path(__file__).parent / "results.jsonl"

V2_COLS = [
    ("doc_recall@1", "DocR@1"),
    ("doc_recall@5", "DocR@5"),
    ("doc_mrr", "MRR"),
    ("answer_hit@1024", "Ans@1k"),
    ("answer_hit@2048", "Ans@2k"),
    ("context_tokens_p50", "CtxTok"),
    ("retrieval_ms_p50", "Ret ms"),
]

GEN_COLS = [
    ("judge_score", "Score"),
    ("correct", "Correct"),
    ("partial", "Partial"),
    ("incorrect", "Wrong"),
    ("no_answer", "NoAns"),
    ("value_hit", "Value"),
    ("value_unclear", "Unclear"),
    ("disagreements", "Disagr"),
    ("answer_s_p50", "Ans s"),
]


def load() -> list[dict]:
    if not RESULTS_LOG.exists():
        return []
    return [json.loads(line) for line in open(RESULTS_LOG) if line.strip()]


def _fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.0f}" if v >= 10 else f"{v:.2f}"
    return str(v)


def print_v2(rows: list[dict]) -> None:
    head = f"{'when':<11} {'dataset':<12} {'label':<16} {'commit':<14} {'machine':<14} {'slice':<11} {'n':>3}"
    head += "".join(f"{short:>8}" for _, short in V2_COLS)
    print(head)
    print("-" * len(head))
    for r in rows:
        m = r.get("machine", {})
        machine = m.get("local_gpu") or f"{m.get('cpu', '')} {m.get('ram_gb', '')}GB"
        commit = r.get("git_commit", "") + ("+dirty" if r.get("git_dirty") else "")
        slices = [("overall", r["overall"])]
        if "unambiguous" in r:
            slices.append(("unambig.", r["unambiguous"]))
        for i, (name, s) in enumerate(slices):
            lead = (f"{r['timestamp'][:10]:<11} {r['dataset']:<12} {r.get('run_label', '')[:16]:<16} "
                    f"{commit:<14} {machine[:14]:<14}") if i == 0 else " " * 71
            print(f"{lead} {name:<11} {s['n']:>3}" + "".join(f"{_fmt(s.get(k)):>8}" for k, _ in V2_COLS))
    print("\nDocR = gold document in the context at rank 1 / within 5; Ans@1k = answer within the first"
          "\n1024 context tokens; CtxTok = median context tokens.")


def print_generation(rows: list[dict]) -> None:
    runs = [r for r in rows if r.get("generation")]
    if not runs:
        return
    print("\nAnswer quality (same retrieved context for every model; unambiguous slice where present):")
    head = f"{'when':<11} {'dataset':<12} {'judge':<28} {'model':<40} {'n':>3}"
    head += "".join(f"{short:>8}" for _, short in GEN_COLS)
    print(head)
    print("-" * len(head))
    for r in runs:
        gen = r["generation"]
        for i, (spec, m) in enumerate(gen["models"].items()):
            s = m.get("unambiguous", m["overall"])
            lead = (f"{r['timestamp'][:10]:<11} {r['dataset']:<12} {(gen.get('judge') or '-')[-28:]:<28}"
                    if i == 0 else " " * 52)
            print(f"{lead} {spec[-40:]:<40} {s['n']:>3}" + "".join(f"{_fmt(s.get(k)):>8}" for k, _ in GEN_COLS)
                  + ("" if s.get("complete", True) else "  INCOMPLETE"))
    print("\nScore = judge mean (correct 1, partial 0.5); Value = answer gives the exact gold value;"
          "\nUnclear = code could not tell; Disagr = judge and value check contradict (read those answers)."
          "\nAns s = median answer latency: cloud models are timed over the network, not comparable with local.")


def print_v1(rows: list[dict]) -> None:
    print("\nHarness v1 (May 2026, standalone chunker; not comparable with the table above):")
    for r in rows:
        o = r.get("overall", {})
        print(f"  {r.get('timestamp', '')[:10]}  {r.get('system', ''):<8} {r.get('run_label', ''):<20} "
              f"R@5={o.get('recall_5', 0):.2f} MRR={o.get('mrr', 0):.2f}  "
              f"(n={r.get('n_eval')}, {r.get('excluded')} excluded)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--last", type=int, help="only the N most recent v2 runs")
    ap.add_argument("--all", action="store_true", help="also list runs of older harness versions (not comparable)")
    ap.add_argument("--dataset", help="personal_in | emanual")
    args = ap.parse_args()

    rows = load()
    current = max((r.get("harness", 1) for r in rows), default=1)
    v2 = [r for r in rows if r.get("harness", 1) >= 2 and (args.all or r["harness"] == current)]
    v1 = [r for r in rows if r.get("harness", 1) < 2]
    if args.dataset:
        v2 = [r for r in v2 if r["dataset"] == args.dataset]
    if args.last:
        v2 = v2[-args.last:]
    if v2:
        print_v2(v2)
        print_generation(v2)
    else:
        print("No runs yet: python -m evals.run_eval")
    if v1 and not args.dataset:
        print_v1(v1)


if __name__ == "__main__":
    main()
