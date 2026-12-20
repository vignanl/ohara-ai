> **Superseded (2026-12-18).** The numbers and plans below date from May 2026 and were measured
> with a standalone chunker, not the shipping pipeline. The current roadmap, measurements and
> design reasoning are in [docs/DESIGN.md](docs/DESIGN.md).

# Ohara Roadmap

Incremental plan for improving retrieval quality, expanding capabilities, and hardening the system for real use.

**Current baseline (2026-05-18):**

| System | R@5 | MRR | S10 R@5 | TV R@5 |
|---|---|---|---|---|
| Ohara + bge-reranker-base | 0.67 | 0.56 | 0.82 | 0.48 |
| Khoj vector-only | 0.67 | 0.57 | 0.78 | 0.55 |

---

## Phase 1 — Close the Gap on Informal Content

**Goal:** TV R@5 from 0.48 → 0.65+ (push into "acceptable" tier); overall R@5 toward 0.72+

The Smart TV manual is the weak spot. Queries like *"How do I turn on GPS?"* are short and keyword-heavy — exactly where dense embedding retrieval struggles and keyword matching excels.

### 1.1 Hybrid Search (BM25 + vector)

**Highest-leverage change.** Add a BM25 index alongside the HNSW vector index. At query time, score each chunk from both and fuse using Reciprocal Rank Fusion (RRF). BM25 catches exact keyword matches; the vector index handles semantic proximity.

- Library: `rank_bm25` (pure Python, no new infra)
- Fusion: `rrf_score = sum(1 / (k + rank_i) for each system)`, k=60
- Expected gain: +0.10–0.15 on TV R@5 (keyword-heavy queries), neutral-to-positive on S10

**Eval gate:** run `eval_retrieval.py` before and after; aim for TV R@5 ≥ 0.60.

### 1.2 Stronger Reranker

Swap `BAAI/bge-reranker-base` for `BAAI/bge-reranker-large` (560M vs 278M params). The larger model scores relevance more accurately, especially for short queries that lack context.

- One-line config change in `reranker/cross_encoder.py`
- Trade-off: ~2× slower reranking (still sub-second on M1 for top-20 candidates)
- Expected gain: +0.03–0.06 MRR

**Eval gate:** MRR ≥ 0.60 overall.

### 1.3 Fairer Khoj Comparison

Khoj's reranker was inactive (`cross-score: null`) in the current comparison. Enable it by configuring a chat model in the Docker Compose setup, then re-run `eval_khoj.py --skip-ingest` to get a true apples-to-apples result.

---

## Phase 2 — Push Retrieval Quality to "Solid" Tier

**Goal:** Overall R@5 ≥ 0.80; maintain S10 lead

### 2.1 Alternative Embedding Models

`nomic-embed-text` is optimized for long document retrieval. For shorter, domain-specific content, alternatives may score better.

Candidates to benchmark (all run locally via Ollama or sentence-transformers):
- `nomic-embed-text:v1.5` — matryoshka embeddings, configurable dimensionality
- `bge-large-en-v1.5` — MTEB top-performer for English retrieval
- `mxbai-embed-large-v1` — strong on asymmetric retrieval (short question → long passage)

**Process:** run `eval_retrieval.py` with each; pick the one with the highest TV+S10 R@5. Update `OHARA_EMBEDDER_MODEL` default if a clear winner emerges.

### 2.2 Adaptive Chunk Sizing

Current setting (512 chars / 64 overlap) is tuned for dense prose. The TV manual has short bullet-point sections that get split unnecessarily, scattering answers across chunks.

- Try 256/32 for the TV corpus, 512/64 for the S10 corpus
- Longer term: **semantic chunking** — split on topic-boundary sentences rather than character counts (using embedding similarity between adjacent sentences)

### 2.3 Query Expansion / HyDE

For factual lookups, generate a *hypothetical answer* to the question (one sentence, no model context needed), embed it, and use that embedding for retrieval instead of the raw question. The hypothetical answer's vocabulary matches the document's phrasing better than the question's vocabulary.

- Cheap to implement: one extra LLM call before retrieval
- Particularly useful for S10 → "How do I transfer files via Bluetooth?" → hypothetical: "To transfer files via Bluetooth, open Settings → Connections → Bluetooth and pair your device…"
- Expected gain: +0.03–0.07 on queries with vocabulary mismatch

---

## Phase 3 — Expand Document Support

**Goal:** Handle the document types people actually have

### 3.1 Markdown (`.md`)

Minimal loader change — strip frontmatter, preserve heading structure as metadata. Useful for notes, wikis, documentation.

### 3.2 Web Pages (URL ingestion)

`GET url → html → BeautifulSoup extract text → existing pipeline`. Add a `UrlLoader` that strips nav/footer boilerplate and preserves article body.

### 3.3 EPUB

PyMuPDF can extract EPUB content. Useful for e-books, exported Kindle highlights.

### 3.4 Email / `.eml`

Use Python's `email` stdlib to extract plain-text body and metadata (from, subject, date). High value for "what did X say about Y?" queries.

### 3.5 Metadata Filtering

Allow queries to scope retrieval to a specific file or date range:
- `"In my Q1 report, what was the revenue?"` → filter `source == q1_report.pdf`
- Chroma already supports metadata filtering; needs routing/query parser update

---

## Phase 4 — Production Readiness

**Goal:** Something others can run without a setup guide

### 4.1 Persistent Conversation History (SQLite)

Current conversation memory is in-process (lost on server restart). Wire up the existing `OHARA_SQLITE_PATH` config to persist conversations to disk. Schema: `conversations(id, created_at)` + `messages(id, conversation_id, role, content, timestamp)`.

### 4.2 Docker Compose Setup

Single `docker-compose.yml` that starts:
- Ohara server (built from `Dockerfile`)
- Ollama sidecar (pre-loaded with `nomic-embed-text` + `llama3.2:3b`)

Zero-dependency local setup: `docker compose up` and it works.

### 4.3 Document Management API

- `GET /api/documents` — list all indexed documents
- `DELETE /api/documents/{id}` — remove document and its chunks from the vector store
- Already has route scaffold in `server/routes/documents.py`

### 4.4 Incremental Re-ingestion

Track document content hashes in SQLite. On re-upload, only re-chunk and re-embed if the file has changed. Currently every upload re-indexes from scratch.

---

## Phase 5 — Quality and Observability

### 5.1 Per-Query Confidence Score

Expose the top chunk's rerank score in the API response. If score < threshold, reply "I couldn't find a confident answer" rather than hallucinating. Currently the threshold exists in the router config but isn't surfaced in the response.

### 5.2 Retrieval Tracing

Add a `debug=true` query param that returns full retrieval trace: all HNSW candidates with scores, reranker scores before/after, which chunks were used in the prompt. Useful for diagnosing bad answers.

### 5.3 Automated Eval in CI

Run `pytest evals/ -m integration` on every PR using GitHub Actions + Ollama service container. Gate merges on end-to-end RAG tests passing. (The full retrieval eval is too slow for CI — only the 8 pytest integration tests.)

---

## Metric Targets

| Milestone | Overall R@5 | TV R@5 | S10 R@5 |
|---|---|---|---|
| Now (Phase 0) | 0.67 | 0.48 | 0.82 |
| After Phase 1 | 0.72+ | 0.62+ | 0.82+ |
| After Phase 2 | 0.80+ | 0.72+ | 0.85+ |
| Stretch | 0.85+ | 0.78+ | 0.90+ |

---

## Quick Wins (Start Here)

Ranked by expected impact-per-hour of effort:

1. **Hybrid search (BM25+vector)** — biggest gain on TV, ~4h to implement
2. **`bge-reranker-large`** — drop-in swap, test in 30 min
3. **Alternative embedding model benchmark** — run `eval_retrieval.py` with 3 models, ~2h
4. **Enable Khoj reranker** — Docker config change + re-eval, ~1h
5. **HyDE** — one LLM call before retrieval, ~3h

Start with 1 and 2 in the same branch — they're independent and compound.
