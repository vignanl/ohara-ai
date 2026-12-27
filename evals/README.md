# Ohara Eval Suite

Two complementary evaluation layers that together answer: *is the system working correctly, and is it good enough to compete?*

---

## Overview

| Layer | What it tests | When to run |
|---|---|---|
| **End-to-end RAG evals** (`test_rag_eval.py`) | Does the full pipeline (retrieve + generate) answer questions correctly from a fixture document? | On every code change (`pytest`) |
| **Retrieval quality harness** (`run_eval.py`) | Indexes a dataset with the real ingest pipeline and scores what the real query path would hand the LLM | Before/after changes to chunking, embedding, reranking or routing |
| Legacy retrieval evals (`eval_retrieval.py`, `eval_khoj.py`) | May 2026 harness: standalone chunker, kept for the Khoj comparison | Historical only |

---

## Retrieval Quality Harness (`run_eval.py`)

```bash
python -m evals.run_eval                                  # both datasets, retrieval only
python -m evals.run_eval --label small-chunks             # tag a run
python -m evals.run_eval --dataset personal_in --limit 3 --llm ollama:llama3.2:3b  # smoke test, not saved
python -m evals.show_results                              # compare runs
```

It uses the normal `OHARA_*` settings, so pointing `OHARA_OLLAMA_BASE_URL` at another
machine measures that machine. Every run appends a summary to `results.jsonl` (git
commit, dirty flag, config, machine) and writes per-question detail to `runs/`
(git-ignored), including which chunks reached the context and their scores.

### What it does differently from the May harness

- **Real pipeline.** Documents go through the converters, enrichment and the configured chunking;
  questions go through `QueryPipeline.retrieve_context`, the same routing, reranking and
  score thresholds the API uses.
- **Chunk-size-fair scoring.** Instead of "does the top chunk contain the answer" (which
  rewards whole-document chunks), it measures how far into the context the answer ends:
  `answer_hit@1024` means the answer is within the first 1024 tokens the LLM would read.
- **No silent exclusions.** Every question counts; any exclusion is listed with a reason.

### Datasets

| Dataset | Documents | Questions | Gold |
|---|---|---|---|
| `personal_in` (in repo) | 8 synthetic Indian personal documents: health policies, ITRs, electricity bills, a bank statement (PDF, XLSX) | 57 | Source document + exact answer string |
| `emanual` (download) | Samsung Galaxy S10 + Smart TV manuals, one file per section | 100 | The section the dataset names for each answer, checked against the text; sections repeating the whole answer count too |

`personal_in` marks 18 questions as **ambiguous** ("this policy" with two policies
indexed) and reports an `unambiguous` slice; answers shorter than 5 letters/digits are
scored at document level only. See `datasets/personal_in/README.md`.

### What stops or voids a run

A score that can't be trusted is worse than none, so the harness stops instead of printing one:

- **Uncommitted code:** nothing is recorded unless the code is committed (`--limit N` still works; it never records).
- **Incomplete data:** a missing question, label or gold document, a document that fails to index, or a question none of whose documents reached the index.
- **Known scores first:** before indexing, made-up contexts and answers go through the scorer. Right ones must score 100%, and wrong, empty and swapped ones 0% (`controls.py`).
- **The judge is tested too:** before any model answers, the judge grades about 40 answers whose grade is known. One mistake stops the run.
- **Failed calls:** each is tried 3 times. If one still fails, that model is marked INCOMPLETE and gets no score, only the range it could be in. Answers cut off at a length limit count as failed.

Every run stores a hash of its documents, questions and labels (`dataset_hash`); compare only runs with the same one.

`python -m evals.mutate` tests the tests: it puts one small bug at a time into a copy of the scoring code and lists the ones no test notices.

### Harness versions

Scores are only comparable within one version. `show_results` lists the newest; `--all` adds
the rest.

- **v3 (2026-12-27)**, after an audit of the labels and scoring:
  - EManual labels came from the first section containing the answer's opening words. TV
    answers often run over several sections, so about 13 labels were a heading page. The
    section the dataset itself names is used now. For the S10 manual both methods agree on
    all 50 questions.
  - One label was a duplicate file that Ohara rightly does not index twice, so it could never
    be found. Identical content now counts.
  - 9 questions excluded because their answer starts with a menu path are back.
  - personal_in: q_0053 and q_0054 asked for an amount but their reference had none; q_0054
    (Star Health premium) is also answered by the policy itself; q_0025, q_0035 and q_0044
    were wrongly marked ambiguous; q_0010 ("30 days") is too common to locate.
  - An answer only counts inside a gold document, and "33,571.00" matches "33,571".
  - The git commit is recorded when a run starts, not when it ends.
- **v2 (2026-12-18)**: real pipeline, chunk-size-fair scoring.
- **v1 (May 2026)**: standalone chunker.

### Known limits

- personal_in has 8 documents: "in top 5" is easy, and the default setup scores 57 of 57.
- Both sets were used to choose settings. There is no held-out set.
- File names reach the index, and the synthetic ones are descriptive
  (`insurance_star_001.pdf`), which helps retrieval.

### Metrics

| Metric | Meaning |
|---|---|
| `doc_recall@1`, `doc_recall@5`, `doc_mrr` | Rank of the first chunk from a gold document in the final context |
| `doc_recall@20_vector` | Gold document among the 20 nearest vectors |
| `doc_recall_candidates` | Gold document among everything the reranker was given |
| `answer_in_context` | The answer appears anywhere in the context |
| `answer_hit@512/1024/2048` | The answer ends within the first N context tokens (bge tokenizer) |
| `context_tokens_p50/p95` | Size of what the LLM has to read; drives latency on small machines |
| `retrieval_ms_p50/p95` | Embed + search + rerank time per question |

### Answer quality across models (`--llm`, `--judge`)

Retrieval runs once per question; then every `--llm` model answers from the **same
context** with the same prompts, so differences come from the model alone. A fixed
`--judge` model grades each answer against the dataset's reference answer.

```bash
python -m evals.run_eval --dataset personal_in \
    --llm ollama:llama3.2:3b \
    --llm openrouter:qwen/qwen3.5-9b \
    --llm openrouter:anthropic/claude-haiku-5.5 \
    --llm openrouter:anthropic/claude-opus-5.5 \
    --judge openrouter:anthropic/claude-opus-5.5
```

Specs are `<provider>:<model>` with providers `ollama`, `openrouter` (`OPENROUTER_API_KEY`),
`openai`, and `compat:<model>@<base_url>` for any OpenAI-compatible server; `--generate`
adds the server's configured LLM. See `llms.py`. Cloud models are used **only to measure**:
the frontier model is the quality ceiling that local models are compared against.
`emanual` answers are paragraphs, so it is only generated with a `--judge`.

| Metric | Meaning |
|---|---|
| `judge_score` | Mean judge grade: correct 1, partial 0.5, incorrect / no answer 0 |
| `correct`, `partial`, `incorrect`, `no_answer` | Share of judged answers per verdict |
| `value_hit`, `value_miss`, `value_unclear` | Does the answer give the gold value, compared by meaning (₹10,00,000 = Rs. 10 lakh)? Checked by code, no judge; `unclear` when another value of the same kind is there too, or after a "not" (personal_in only) |
| `disagreements` | Answers where the judge and the value check contradict each other. Read these: one of the two is wrong |
| `complete` | False when any answer or grade failed; then there is no score |
| `answer_s_p50/p95` | Seconds per answer; cloud latency includes the network, so compare local with local |

Models run at temperature 0 where the provider allows it (`openai:` models use their
default). OpenRouter can serve one open-weight model from hosts with different quantization,
so small differences between two runs are not findings.

The judge sees the question, the reference and the answer, not the context: it grades
correctness, not faithfulness. Its model is stored with every run; a judge may favour its
own family, so a cross-check with a judge from another vendor is cheap.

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
cd ohara-ai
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
# From the ohara/ project root:
bash evals/download_eval_data.sh
```

Downloads four files into `../eval_data/` (one level above `ohara/`):

```
eval_data/
  s10_manual_corpus.json        917 KB — S10 manual sections
  smart_tv_manual_corpus.json   281 KB — Smart TV manual sections
  s10_qa.csv                    50 QA pairs
  smart_tv_qa.csv               50 QA pairs
```

---

## Legacy: Ohara Retrieval Eval (`eval_retrieval.py`, May 2026)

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
cd ohara-ai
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
3. Chunk that section with Ohara's exact `RecursiveTextChunker` (chunk_size=512, overlap=64)
4. The chunk(s) containing the answer are the GT set
5. A retrieval pass scores 1.0 if any top-5 chunk ID is in the GT set

---

## Khoj Comparison Eval (`eval_khoj.py`)

### Purpose

Apples-to-apples comparison against [Khoj](https://github.com/khoj-ai/khoj), an open-source personal AI assistant targeting the same use case. Same corpus, same 73 questions, same metrics.

**GT method for Khoj:** entry text matching — a hit if any returned chunk's `entry` text contains the answer substring. Equivalent to Ohara's chunk-level GT, without needing to know Khoj's internal chunk IDs.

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
cd ohara-ai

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
python evals/show_results.py --system ohara   # filter by system
python evals/show_results.py --last 5     # most recent 5 runs
```

### Current results (as of 2026-05-18)

| System | Run | R@5 | P@5 | MRR | S10 R@5 | TV R@5 |
|---|---|---|---|---|---|---|
| Ohara | no-reranker | 0.59 | 0.12 | 0.42 | 0.72 | 0.42 |
| Ohara | bge-reranker-base | 0.67 | 0.13 | 0.56 | 0.82 | 0.48 |
| Khoj | vector-only | 0.67 | 0.15 | 0.57 | 0.78 | 0.55 |

**Key observations:**
- Ohara with reranker ties Khoj vector-only overall (R@5=0.67)
- Ohara wins on S10 (0.82 vs 0.78) — reranker earns its keep on structured device manuals
- Khoj wins on Smart TV (0.55 vs 0.48) — `thenlper/gte-small` handles shorter, informal TV remote content better
- Khoj's reranker was inactive (`cross-score=null`) in this self-hosted run — enabling it would likely push Khoj ahead
- Reranker delta MRR for Ohara: +0.14 (no-reranker 0.42 → reranker 0.56)

**Thresholds to aim for:**

| Level | Recall@5 |
|---|---|
| Broken | < 0.65 |
| Acceptable | 0.65 – 0.79 |
| Solid | 0.80+ |

Ohara with reranker clears "solid" on S10. Smart TV is below "acceptable" for both systems, largely due to data quality (16/50 TV questions have paraphrased answers with no verbatim GT).

---

## File Reference

```
evals/
  README.md                 This file
  results.jsonl             Append-only results log (one JSON record per run)
  show_results.py           Comparison table viewer
  eval_retrieval.py         Ohara retrieval eval (Recall@5, P@5, MRR)
  eval_khoj.py              Khoj retrieval eval for direct comparison
  download_eval_data.sh     One-time data download script
  setup_khoj.sh             One-time Khoj Docker setup helper
  test_rag_eval.py          End-to-end RAG quality tests (pytest)
  conftest.py               Session-scoped eval_pipeline fixture for pytest
  fixtures/
    apex_policy.txt         Fictional insurance policy used by test_rag_eval.py
```
