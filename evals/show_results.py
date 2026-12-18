#!/usr/bin/env python3
"""
Show all saved retrieval eval results as a comparison table.

Usage:
    python evals/show_results.py              # all results
    python evals/show_results.py --last 5     # most recent 5 runs
    python evals/show_results.py --system ohara
"""

import argparse
import json
from pathlib import Path

RESULTS_LOG = Path(__file__).parent / "results.jsonl"

# Runs logged before the rename recorded system "mimamsa"; treat them as "ohara" when filtering.
_SYSTEM_ALIASES = {"mimamsa": "ohara"}


def load_results(system_filter: str | None = None) -> list[dict]:
    if not RESULTS_LOG.exists():
        return []
    rows = []
    with open(RESULTS_LOG) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            system = _SYSTEM_ALIASES.get(r.get("system", ""), r.get("system", ""))
            if system_filter and system != system_filter:
                continue
            rows.append(r)
    return rows


def fmt(v: float) -> str:
    return f"{v:.2f}"


def print_table(rows: list[dict]) -> None:
    if not rows:
        print("No results found.")
        return

    header = (
        f"{'#':<3}  {'Timestamp':<20}  {'System':<10}  {'Run':<22}  "
        f"{'R@5':>5}  {'P@5':>5}  {'MRR':>5}  "
        f"{'S10 R@5':>7}  {'TV R@5':>6}  {'N':>4}"
    )
    sep = "-" * len(header)
    print(sep)
    print(header)
    print(sep)

    for i, r in enumerate(rows, 1):
        o   = r.get("overall", {})
        s10 = r.get("s10", {})
        tv  = r.get("tv",  {})
        print(
            f"{i:<3}  {r.get('timestamp',''):<20}  "
            f"{r.get('system',''):<10}  {r.get('run_label',''):<22}  "
            f"{fmt(o.get('recall_5',0)):>5}  "
            f"{fmt(o.get('precision_5',0)):>5}  "
            f"{fmt(o.get('mrr',0)):>5}  "
            f"{fmt(s10.get('recall_5',0)):>7}  "
            f"{fmt(tv.get('recall_5',0)):>6}  "
            f"{r.get('n_eval',0):>4}"
        )

    print(sep)
    print(f"\nTotal runs: {len(rows)}  |  Log: {RESULTS_LOG}")

    # Best run per system
    by_system: dict[str, dict] = {}
    for r in rows:
        sys = r.get("system", "")
        if sys not in by_system or r["overall"].get("mrr", 0) > by_system[sys]["overall"].get("mrr", 0):
            by_system[sys] = r

    print("\nBest MRR per system:")
    for sys, r in sorted(by_system.items()):
        o = r["overall"]
        print(
            f"  {sys:<10} {r['run_label']:<22} "
            f"R@5={fmt(o['recall_5'])}  MRR={fmt(o['mrr'])}  ({r['timestamp']})"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--last",   type=int,  default=None, help="Show only the N most recent runs")
    parser.add_argument("--system", type=str,  default=None, help="Filter by system name (ohara / khoj)")
    args = parser.parse_args()

    rows = load_results(system_filter=args.system)
    if args.last:
        rows = rows[-args.last:]
    print_table(rows)


if __name__ == "__main__":
    main()
