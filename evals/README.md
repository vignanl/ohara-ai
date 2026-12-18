# Mimamsa Eval Suite

Two complementary evaluation layers that together answer: *is the system working correctly, and is it good enough to compete?*

---

## Overview

| Layer | What it tests | When to run |
|---|---|---|
| **End-to-end RAG evals** (`test_rag_eval.py`) | Does the full pipeline (retrieve + generate) answer questions correctly from a fixture document? | On every code change (`pytest`) |
| **Retrieval quality evals** (`eval_retrieval.py`, `eval_khoj.py`) | How well does the retriever surface the right chunks from a real-world benchmark corpus? | Before/after changes to chunking, embedding, or reranking |

---

## End-to-End RAG Evals (`test_rag_eval.py`)

### Purpose

Regression guard for the full pipeline. Catches breakage in routing, retrieval, generation, or prompt construction before it ships. These are fast integration tests you run locally.

### Fixture document

`fixtures/apex_policy.txt` — a fictional Apex Health insurance policy (policy ID AX-2024-88743, holder Alex Jordan). It contains specific verifiable facts:

| Fact | Value |
|---|---|
| Monthly premium | $340 |
| Annual deductible | $1,500 |
| Mental health sessions/year | 30 |
| Claim filing deadline | 90 days |
| Exclusions | Dental, vision |

### Running

```bash
# Requires Ollama running with nomic-embed-text and llama3.2:3b pulled
cd mimamsa
pytest evals/ -v -m integration
```

Auto-skips if Ollama is not reachable — safe to run in CI where Ollama is unavailable.

### Tests

| Test | Type | Checks |
|---|---|---|
| `test_lookup_monthly_premium` | Lookup | Answer contains "340" |
| `test_lookup_claim_deadline` | Lookup | Answer contains "90" |
| `test_lookup_mental_health_sessions` | Lookup | Answer contains "30" |
| `test_lookup_primary_care_copay` | Lookup | Answer contains "30" |
| `test_lookup_not_covered` | Lookup | Answer contains "dental", "vision" |
| `test_summary_policy_overview` | Summary | Answer contains "premium", "deductible"; no refusals |
| `test_conversational_greeting` | Conversational | No chunks retrieved; no hallucinated policy facts |
| `test_out_of_scope_query` | Regression | Returns "paris" or a refusal; no policy chunks in sources |

---

## Retrieval Quality Evals

### Purpose

Measures whether the retriever actually surfaces the right content — independent of LLM generation quality. Uses the **EManual benchmark** (Samsung Galaxy S10 + Smart TV Remote manuals) as a realistic stand-in for personal document RAG: structured prose, domain-specific vocabulary, short factual questions.

Tracked metrics let you see at a glance whether a change to chunking, embedding model, or reranker made things better or worse.

### Dataset — EManual

- **Source:** [github.com/abhi1nandy2/EMNLP-2021-Findings](https://github.com/abhi1nandy2/EMNLP-2021-Findings)
- **Corpus:** 451 Samsung Galaxy S10 sections + 259 Samsung Smart TV Remote sections
- **Questions:** 50 QA pairs per device (100 total)
- **Ground truth:** verbatim answer text substring-matched against corpus sections; the chunk(s) containing the answer are the relevant set

**Why 73 questions instead of 100?**

27 questions are excluded at eval time:
- 21 have no verbatim GT section (the dataset's answers are paraphrased, not direct extracts)
- 6 answers span a chunk boundary and fall in no single chunk

The same 73 questions are used for every system so comparisons are fair.

### One-time data download

```bash
# From the mimamsa/ project root:
bash evals/download_eval_data.sh
```

Downloads four files into `../eval_data/` (one level above `mimamsa/`):

```
eval_data/
  s10_manual_corpus.json        917 KB — S10 manual sections
  smart_tv_manual_corpus.json   281 KB — Smart TV manual sections
  s10_qa.csv                    50 QA pairs
  smart_tv_qa.csv               50 QA pairs
```

---

## Mimamsa Retrieval Eval (`eval_retrieval.py`)

### What it measures

Two runs back-to-back against the same indexed corpus:

| Run | Retriever | Reranker |
|---|---|---|
| Run 1 | HNSW top-5 | None (passthrough) |
| Run 2 | HNSW top-20 | BAAI/bge-reranker-base → top-5 |

### Requirements

Ollama running with `nomic-embed-text` pulled:

```bash
ollama pull nomic-embed-text
```

### Running

```bash
cd mimamsa
python evals/eval_retrieval.py
```

Takes ~30 minutes (embedding 718 chunks + 146 query passes).

```bash
# Fast ground-truth coverage check only (no models needed, ~10s):
python evals/eval_retrieval.py --analyze-gt
```

### Ground truth method

For each question:
1. Normalize answer text (collapse whitespace)
2. Try to find which corpus section contains the answer using progressive snippets: 80 → 60 → 40 chars
3. Chunk that section with Mimamsa's exact `RecursiveTextChunker` (chunk_size=512, overlap=64)
4. The chunk(s) containing the answer are the GT set
5. A retrieval pass scores 1.0 if any top-5 chunk ID is in the GT set

---

## Khoj Comparison Eval (`eval_khoj.py`)

### Purpose

Apples-to-apples comparison against [Khoj](https://github.com/khoj-ai/khoj), an open-source personal AI assistant targeting the same use case. Same corpus, same 73 questions, same metrics.

**GT method for Khoj:** entry text matching — a hit if any returned chunk's `entry` text contains the answer substring. Equivalent to Mimamsa's chunk-level GT, without needing to know Khoj's internal chunk IDs.

### Setup (one time)

```bash
# Clone and start Khoj
git clone --depth 1 https://github.com/khoj-ai/khoj ~/Projects/khoj
cd ~/Projects/khoj
docker compose up -d database server

# Wait for "Khoj is ready to engage" in logs:
docker compose logs -f server
```

Khoj's default `docker-compose.yml` already has `--anonymous-mode` — no API key needed.

Health check: `curl http://localhost:42110/api/health` → `{"email": "default@example.com"}`

### Running

```bash
cd mimamsa

# First run: ingest corpus + eval (~5 min)
python evals/eval_khoj.py

# Subsequent runs: skip re-ingestion
python evals/eval_khoj.py --skip-ingest

# Debug response format (prints raw Khoj response for first query):
python evals/eval_khoj.py --skip-ingest --inspect

# Ground truth coverage only (no Khoj needed):
python evals/eval_khoj.py --analyze-gt
```

### Khoj config defaults (as of May 2026)

| Component | Model |
|---|---|
| Embedding | `thenlper/gte-small` (via sentence-transformers) |
| Reranker | `mixedbread-ai/mxbai-rerank-xsmall-v1` (not active in default self-hosted) |
| Vector store | PostgreSQL + pgvector |

---

## Metrics

All three metrics use binary relevance (a chunk is either relevant or not):

**Recall@5** — Did the right chunk appear anywhere in the top 5?
```
1.0 if any top-5 chunk is relevant, else 0.0
```
Most important metric. Answers: *does the system find the right content at all?*

**Precision@5** — What fraction of the top 5 were relevant?
```
(# relevant chunks in top 5) / 5
```
Low precision is expected in single-answer retrieval — there is typically only one relevant chunk per question.

**MRR (Mean Reciprocal Rank)** — How high does the first relevant chunk rank?
```
1/rank_of_first_relevant_chunk  (0.0 if not found)
```
Answers: *how much scrolling does a user have to do?* MRR=1.0 means the answer was always first.

---

## Results Log (`results.jsonl`)

Every eval run appends one JSON record per run to `evals/results.jsonl`. Use `show_results.py` to view:

```bash
python evals/show_results.py              # full history table
python evals/show_results.py --system mimamsa   # filter by system
python evals/show_results.py --last 5     # most recent 5 runs
```

### Current results (as of 2026-05-18)

| System | Run | R@5 | P@5 | MRR | S10 R@5 | TV R@5 |
|---|---|---|---|---|---|---|
| Mimamsa | no-reranker | 0.59 | 0.12 | 0.42 | 0.72 | 0.42 |
| Mimamsa | bge-reranker-base | 0.67 | 0.13 | 0.56 | 0.82 | 0.48 |
| Khoj | vector-only | 0.67 | 0.15 | 0.57 | 0.78 | 0.55 |

**Key observations:**
- Mimamsa with reranker ties Khoj vector-only overall (R@5=0.67)
- Mimamsa wins on S10 (0.82 vs 0.78) — reranker earns its keep on structured device manuals
- Khoj wins on Smart TV (0.55 vs 0.48) — `thenlper/gte-small` handles shorter, informal TV remote content better
- Khoj's reranker was inactive (`cross-score=null`) in this self-hosted run — enabling it would likely push Khoj ahead
- Reranker delta MRR for Mimamsa: +0.14 (no-reranker 0.42 → reranker 0.56)

**Thresholds to aim for:**

| Level | Recall@5 |
|---|---|
| Broken | < 0.65 |
| Acceptable | 0.65 – 0.79 |
| Solid | 0.80+ |

Mimamsa with reranker clears "solid" on S10. Smart TV is below "acceptable" for both systems, largely due to data quality (16/50 TV questions have paraphrased answers with no verbatim GT).

---

## File Reference

```
evals/
  README.md                 This file
  results.jsonl             Append-only results log (one JSON record per run)
  show_results.py           Comparison table viewer
  eval_retrieval.py         Mimamsa retrieval eval (Recall@5, P@5, MRR)
  eval_khoj.py              Khoj retrieval eval for direct comparison
  download_eval_data.sh     One-time data download script
  setup_khoj.sh             One-time Khoj Docker setup helper
  test_rag_eval.py          End-to-end RAG quality tests (pytest)
  conftest.py               Session-scoped eval_pipeline fixture for pytest
  fixtures/
    apex_policy.txt         Fictional insurance policy used by test_rag_eval.py
```
