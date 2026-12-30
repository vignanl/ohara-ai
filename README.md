# Ohara

**Ask anything about your files.**

> **Status: in progress toward v0.1.** Folder sync, ingestion, retrieval and the REST API
> work today; the OpenAI-compatible endpoint (for Open WebUI) and Docker Compose setup are
> next. Measured results and design reasoning: [docs/DESIGN.md](docs/DESIGN.md).

_Formerly named Mimamsa._

Ohara is a local-first document intelligence system built on a Retrieval-Augmented Generation (RAG) pipeline. Point it at the folders where your PDFs, spreadsheets and other documents already live; Ohara keeps them indexed as files are added, edited, moved or deleted. Then ask questions in plain English — it retrieves the relevant context and generates a grounded answer. Everything runs on your machine; no data leaves unless you configure a cloud LLM.

---

## Architecture

Design decisions, the use case behind them, measured results and the roadmap are in
[docs/DESIGN.md](docs/DESIGN.md).

```
                         ┌──────────────┐
                         │   REST API   │
                         │              │
                         └──────┬───────┘
                                │
                    ┌───────────▼────────────┐
                    │      QueryPipeline     │
                    │  Router 1 → Retrieve   │
                    │  Router 2 → Synthesize │
                    └───────────┬────────────┘
                                │
          ┌─────────────────────┼─────────────────────┐
          │                     │                     │
   ┌──────▼──────┐      ┌───────▼──────┐    ┌────────▼──────┐
   │  Embedder   │      │  ChromaDB    │    │     LLM       │
   │  (Ollama /  │      │  (vectors)   │    │  (Ollama /    │
   │   OpenAI)   │      │              │    │  Anthropic /  │
   └─────────────┘      └──────────────┘    │   OpenAI)     │
                                            └───────────────┘
                               │
                    ┌──────────▼──────────┐
                    │   SQLiteDocIndex    │
                    │  (document sidecar) │
                    └─────────────────────┘

Sync:    Folders (OHARA_DOCS_DIRS) → new / edited / moved / deleted files
Ingest:  File → Converter → EnrichmentPipeline → TieredChunker → Embedder → ChromaDB + SQLite
Query:   Query → Router 1 (retrieval) → Router 2 (synthesis) → LLM (prose or code-gen)
```

### Folder sync

Set `OHARA_DOCS_DIRS` to one or more folders. Ohara scans them at startup and then every `OHARA_SYNC_INTERVAL` seconds:

| Change on disk | What Ohara does |
|---|---|
| New file | Ingests it |
| Edited file | Ingests the new content and removes the old version |
| Moved or renamed file | Same sha256, so only the stored path changes (no re-embedding) |
| Deleted file | Removes its chunks from ChromaDB, then its record from SQLite |

Unchanged files are recognised by size and mtime, so they are not re-read. A configured folder that is missing (for example an unmounted drive) is skipped and its documents are kept. Hidden files and Office lock files (`~$…`) are ignored.

### Ingest pipeline

1. **Converter** — converts each file format to a canonical hybrid Markdown with ```` ```ohara-table ```` fences for tabular data
2. **EnrichmentPipeline** — classifies the document (`payslip`, `invoice`, `contract`, `report`, `receipt`, `form`, `other`), extracts the first date, and extracts key phrases
3. **Search small, read whole** (`OHARA_CHUNKING=small2big`, the default) — each document is split twice:
   - **Read units**, what the LLM reads: the whole document if it is up to 3,000 tokens (tables included), otherwise one unit per page or sheet; a page still over 2,000 tokens is split on headings. Tables are never split. Stored in SQLite.
   - **Search units**, what is embedded and reranked: pieces of about 120 words cut from each read unit, with table rows written out as `header: value` text and a file and page label. Stored in ChromaDB and in an SQLite full-text index, each pointing to its read unit.
   - The older **tiered** mode (`OHARA_CHUNKING=tiered`) searches and reads the same chunk: whole document under 2,000 prose words, one chunk per page under 8,000, heading splits above.
4. **SQLiteDocIndex** — writes a per-document sidecar record (tier, has_tables, page_count, category, doc_date, key_phrases) for fast SQL-based filtering without scanning ChromaDB

### Query pipeline

**Router 1 — retrieval strategy:**

| Type | Strategy | Examples |
|---|---|---|
| `lookup` | top-30 search units by meaning + 10 by exact words (BM25) → rerank → their read units, up to 5 and 4,000 tokens, without documents that score under 5% of the best one | "What is my monthly premium?" |
| `summary` | top-100 search units by meaning + 10 by exact words → rerank → read units within the budget, in document order | "Summarize this policy" |
| `conversational` | No retrieval | "Thanks!", "Hello" |

**Router 2 — synthesis path:**

| Type | Path | Examples |
|---|---|---|
| `aggregative` | Worked out over several rows: table code-gen → pandas sandbox → answer | "Total salary last 6 months", "How many invoices over $500?" |
| `descriptive` | Multi-source synthesis prompt | "Summarize the contract terms", "List all transactions" |
| `extractive` | Precise fact-extraction prompt | "What is the wifi password?", "When does the warranty expire?" |
| `conversational` | Generic prompt | "Hello", "Thanks!" |

When a question fits several documents ("What is the current meter reading?" with two people's bills), the prompt asks for the answer from each, by file name, instead of one picked silently.

The aggregative path generates pandas code via LLM, executes it in a subprocess sandbox, and returns the computed result. The script gets no environment variables, so no API keys, and may not touch files, the network or other programs. On failure, or when the script finds nothing, it falls back to prose RAG.

---

## Prerequisites

| Dependency | Purpose | Install |
|---|---|---|
| Python 3.11+ | Runtime | [python.org](https://www.python.org) |
| [Ollama](https://ollama.com) | Local LLM + embeddings | `brew install ollama` |
| `nomic-embed-text` | Default embedding model | `ollama pull nomic-embed-text` |
| `llama3.2:3b` | Default LLM | `ollama pull llama3.2:3b` |

Ollama is required for the default (fully local) setup. You can swap to OpenAI or Anthropic via `.env` without Ollama.

---

## Quick Start

```bash
# 1. Clone
git clone https://github.com/vignanl/ohara-ai.git
cd ohara-ai

# 2. Create virtual environment and install
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 3. Configure (defaults work out of the box with Ollama)
cp .env.example .env

# 4. Start Ollama (if not already running)
ollama serve &

# 5. Tell Ohara where your documents live (comma-separated)
echo 'OHARA_DOCS_DIRS=~/Documents/Papers' >> .env

# 6. Start the server
uvicorn ohara.server.app:app --host 0.0.0.0 --port 8042
# → API docs at http://localhost:8042/docs
```

The first sync pass starts in the background; check progress with `curl http://localhost:8042/api/sync`.

---

## Configuration

Copy `.env.example` to `.env` and set the variables you need:

```bash
# LLM provider: ollama | anthropic | openai
OHARA_LLM_PROVIDER=ollama
OHARA_LLM_MODEL=llama3.2:3b

# Embedding provider: ollama | openai
OHARA_EMBEDDER_PROVIDER=ollama
OHARA_EMBEDDER_MODEL=nomic-embed-text

# Ollama server (if not on localhost)
OHARA_OLLAMA_BASE_URL=http://localhost:11434

# API keys (only needed for cloud providers)
OHARA_ANTHROPIC_API_KEY=
OHARA_OPENAI_API_KEY=

# Chunking
OHARA_CHUNK_SIZE=512
OHARA_CHUNK_OVERLAP=64

# Chunking mode: small2big (default) or tiered; changing it needs a re-index
OHARA_CHUNKING=small2big
OHARA_READ_WHOLE_TOKENS=3000   # documents up to this are read whole
OHARA_CONTEXT_BUDGET=4000      # most tokens of document text per answer
OHARA_KEYWORD_TOP_K=10         # exact-word (BM25) hits added to the vector hits, 0 = off

# Tier thresholds (tiered mode only, counted in prose words)
OHARA_TIER1_TOKENS=2000
OHARA_TIER2_TOKENS=8000

# Vector store
OHARA_CHROMA_DIR=./data/chroma

# SQLite sidecar (doc index + conversation memory)
OHARA_SQLITE_PATH=./data/ohara.db

# Server
OHARA_SERVER_HOST=0.0.0.0
OHARA_SERVER_PORT=8042

# Folder sync: comma-separated folders to keep indexed; seconds between passes (0 = startup only)
OHARA_DOCS_DIRS=~/Documents/Papers
OHARA_SYNC_INTERVAL=300
```

### Using Anthropic Claude

```bash
OHARA_LLM_PROVIDER=anthropic
OHARA_LLM_MODEL=claude-haiku-4-5-20251001
OHARA_ANTHROPIC_API_KEY=sk-ant-...
```

### Using OpenAI

```bash
OHARA_LLM_PROVIDER=openai
OHARA_LLM_MODEL=gpt-4o-mini
OHARA_EMBEDDER_PROVIDER=openai
OHARA_EMBEDDER_MODEL=text-embedding-3-small
OHARA_OPENAI_API_KEY=sk-...
```

---

## REST API

### Folder sync

```bash
# Status: configured folders and the last pass (added / updated / moved / removed)
curl http://localhost:8042/api/sync

# Run a pass now (add ?rehash=true to re-read every file instead of trusting size/mtime)
curl -X POST http://localhost:8042/api/sync
```

### One-off ingest of a folder

Adds new documents only and never deletes. Use `OHARA_DOCS_DIRS` for folders you want kept in sync.

```bash
curl -X POST http://localhost:8042/api/ingest \
  -H "Content-Type: application/json" \
  -d '{"path": "/path/to/folder"}'
```

### Ask a question

```bash
curl -X POST http://localhost:8042/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the annual deductible?", "conversation_id": "abc123"}'
```

Response:
```json
{
  "answer": "The annual deductible is $1,500.",
  "sources": [{"chunk_id": "doc::3", "score": 0.91, "text": "..."}],
  "conversation_id": "abc123",
  "elapsed_ms": 420
}
```

### List indexed documents

```bash
# All documents
curl http://localhost:8042/api/documents

# Filter by category, tier, or table presence
curl "http://localhost:8042/api/documents?category=payslip"
curl "http://localhost:8042/api/documents?tier=T3&has_tables=true"
curl "http://localhost:8042/api/documents?source=local&limit=20&offset=0"
```

Response includes enrichment metadata for each document:
```json
{
  "documents": [
    {
      "doc_id": "abc123",
      "path": "/docs/payslip-jan.pdf",
      "source": "local",
      "mime_type": "application/pdf",
      "has_tables": true,
      "tier": "T2",
      "page_count": 2,
      "prose_token_count": 1840,
      "indexed_at": "2026-05-20T10:00:00+00:00",
      "category": "payslip",
      "doc_date": "2026-01-31",
      "key_phrases": "salary, deduction, net pay, gross pay, tax"
    }
  ],
  "total": 1
}
```

### Health check

```bash
curl http://localhost:8042/api/health
```

---

## Supported File Types

| Format | MIME type | Library |
|---|---|---|
| PDF | `application/pdf` | PyMuPDF |
| Word (`.docx`) | `application/vnd.openxmlformats-officedocument.wordprocessingml.document` | python-docx |
| Excel (`.xlsx`) | `application/vnd.openxmlformats-officedocument.spreadsheetml.sheet` | openpyxl |
| CSV | `text/csv` | Built-in |
| Plain text (`.txt`) | `text/plain` | Built-in |
| HTML | `text/html` | BeautifulSoup4 |
| PowerPoint (`.pptx`) | `application/vnd.openxmlformats-officedocument.presentationml.presentation` | python-pptx |
| EPUB | `application/epub+zip` | ebooklib |

Tables in PDF, DOCX, XLSX, and CSV are preserved as structured JSON fences in the hybrid Markdown format and can be queried numerically (totals, averages, comparisons) via the aggregative code-gen path.

---

## Running Tests

```bash
# Unit tests (no external dependencies)
pytest tests/ -v

# End-to-end RAG tests (requires Ollama running — auto-skips if unreachable)
pytest evals/ -v -m integration
```

The unit test suite covers converters, chunking, enrichment, retrieval routing, synthesis routing, table code-gen, sandbox execution, SQLite doc index, conversation memory, and query dispatch, folder sync and the eval metrics (455 tests).

---

## Retrieval Benchmarks

Measured with the harness in `evals/`, which indexes each dataset through the real ingest
pipeline and asks every question through the same query path as the API. Machine: 8 GB
Apple M1, CPU reranking. Every number below is a run recorded in `evals/results.jsonl`
(commit 7a94944, labels `v3-tiered` and `v3-default`).

| Dataset | Questions | Chunking | Right document first | In top 5 | Median context (tokens) | Retrieval time (median) |
|---|---|---|---|---|---|---|
| Personal documents (synthetic: policies, tax returns, bills, bank statement) | 57 | tiered | 0.74 | 0.89 | 3,974 | 3.0 s |
| | | **small2big + keyword (default)** | **0.88** | **1.00** | 3,712 | 3.3 s |
| EManual: Samsung S10 manual | 50 | tiered | 0.78 | 0.86 | 511 | 2.0 s |
| | | **small2big + keyword (default)** | **0.82** | **0.94** | 697 | 2.0 s |
| EManual: Samsung Smart TV manual | 50 | tiered | **0.72** | 0.86 | 919 | 2.9 s |
| | | **small2big + keyword (default)** | 0.66 | **0.90** | 1,647 | 1.9 s |

Both use the same embedder (nomic-embed-text) and reranker (bge-reranker-base, 512 tokens).

What these show (details in [docs/DESIGN.md](docs/DESIGN.md)):

- Searching small pieces finds more of the right documents, most clearly on the personal set
  (6 questions gained in the top 5, none lost). On the TV manual the older mode puts the
  right section first slightly more often.
- With the default settings the right section reaches the reranker for all 100 manual
  questions; the 8 that miss the top 5 are lost in reranking. A larger reranker
  (`BAAI/bge-reranker-v2-m3`) gets 97 of 100 into the top 5, at 8.8 s per question on this
  laptop.

How far to trust them:

- **Corrected on 2026-12-27.** Earlier versions of this table were scored with wrong labels:
  many TV questions pointed at a heading page instead of the section with the answer, and 9
  questions were left out. Ohara did not change; the scoring did. TV numbers rose most
  (top 5 was shown as 0.63).
- The personal set has only 8 documents, so "in top 5" is easy there and 1.00 means the
  test has run out of room, not that retrieval is perfect.
- Settings were chosen while looking at these same questions; there is no held-out set yet.
- Differences of two or three questions are within noise.
- This is retrieval only: whether the answer the LLM writes is right is not measured yet.

### Running evals yourself

```bash
bash evals/download_eval_data.sh            # one-time: EManual data
python -m evals.run_eval                    # both datasets, retrieval only
python -m evals.run_eval --dataset personal_in --llm ollama:llama3.2:3b \
    --judge openrouter:<frontier-model>     # answer quality, graded by a judge model
python -m evals.show_results                # compare runs
```

See [evals/README.md](evals/README.md) for datasets, metrics and the earlier (May 2026)
comparison with Khoj, which used a different harness and is not comparable.

---

## Project Structure

```
ohara/
├── ohara/              # Core library
│   ├── converters/       # Per-format converters → hybrid Markdown
│   ├── chunker/          # TieredChunker (T1/T2/T3) + RecursiveTextChunker
│   ├── codegen/          # Table code-gen: extractor, generator, sandbox
│   ├── embedder/         # Ollama / OpenAI embeddings
│   ├── llm/              # Ollama / Anthropic / OpenAI LLMs
│   ├── memory/           # SQLiteConversationMemory + InMemoryConversationMemory
│   ├── models.py         # HybridDocument, Chunk, TableData, SandboxResult, …
│   ├── pipeline/         # Ingest, Retrieve, Query, Enrich pipelines
│   ├── prompt/           # PromptBuilder (extractive / descriptive / generic)
│   ├── reranker/         # CrossEncoderReranker (BAAI/bge-reranker-base)
│   ├── router/           # RetrievalRouter + QueryRouter (synthesis classifier)
│   ├── server/           # FastAPI app + routes
│   ├── sources/          # DocumentSource (LocalFileSystemSource)
│   ├── store/            # ChromaVectorStore + SQLiteDocIndex
│   └── sync.py           # FolderSync: keeps OHARA_DOCS_DIRS indexed
├── tests/                # Unit tests (455 tests, no external dependencies)
├── evals/                # Retrieval benchmarks and end-to-end RAG tests
│   ├── eval_retrieval.py
│   ├── eval_khoj.py
│   ├── test_rag_eval.py
│   ├── results.jsonl
│   └── README.md
├── examples/             # Standalone usage scripts
├── data/                 # Local vector store + SQLite DB (git-ignored)
├── pyproject.toml
└── .env.example
```

---

## Library Usage

```python
from ohara import build_ingestion_pipeline, build_query_pipeline
from ohara.config import OharaConfig
from ohara.sources.local import LocalFileSystemSource

config = OharaConfig.from_env()
source = LocalFileSystemSource("./my-docs", extensions=[".pdf", ".docx", ".xlsx"])

# Ingest (with enrichment enabled by default)
pipeline = build_ingestion_pipeline(config, source, with_enrichment=True)
stats = pipeline.run()
print(f"Indexed {stats.indexed} documents, {len(stats.errors)} errors")

# Query
qp = build_query_pipeline(config)
result = qp.query("What is the total salary for March?", conversation_id="session-1")
print(result.answer)
```

---

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
