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
3. **TieredChunker** — assigns a tier based on document size and chunks accordingly:
   - **T1** (< 2 000 prose tokens) — whole document as one chunk
   - **T2** (< 8 000 prose tokens) — one chunk per page / sheet
   - **T3** (≥ 8 000 prose tokens) — heading-boundary splits; tables are always atomic chunks
4. Embeddings use prose-only text (fences stripped); full text with table JSON is stored in ChromaDB
5. **SQLiteDocIndex** — writes a per-document sidecar record (tier, has_tables, page_count, category, doc_date, key_phrases) for fast SQL-based filtering without scanning ChromaDB

### Query pipeline

**Router 1 — retrieval strategy:**

| Type | Strategy | Examples |
|---|---|---|
| `lookup` | HNSW top-20 → rerank → top-5, strict threshold | "What is my monthly premium?" |
| `summary` | HNSW top-100 → restore doc order → LLM | "Summarize this policy" |
| `conversational` | No retrieval | "Thanks!", "Hello" |

**Router 2 — synthesis path:**

| Type | Path | Examples |
|---|---|---|
| `aggregative` | Table code-gen → pandas sandbox → answer | "Total salary last 6 months", "How many invoices over $500?" |
| `descriptive` | Multi-source synthesis prompt | "Summarize the contract terms", "List all transactions" |
| `extractive` | Precise fact-extraction prompt | "What is the wifi password?", "When does the warranty expire?" |
| `conversational` | Generic prompt | "Hello", "Thanks!" |

The aggregative path generates pandas code via LLM, executes it in a subprocess sandbox, and returns the computed result. On failure it falls back to prose RAG.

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

# Tier thresholds (prose tokens)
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

The unit test suite covers converters, chunking, enrichment, retrieval routing, synthesis routing, table code-gen, sandbox execution, SQLite doc index, conversation memory, and query dispatch, folder sync and the eval metrics (226 tests).

---

## Retrieval Benchmarks

Measured with the harness in `evals/`, which indexes each dataset through the real ingest
pipeline and asks every question through the same query path as the API. Machine: 8 GB
Apple M1, CPU reranking. Every number below is a run recorded in `evals/results.jsonl`;
accuracy was identical across repeated runs, latency ranges over them (the laptop was swapping).

| Dataset | Questions | Gold document first | Gold document in top 5 | Median context (tokens) | Retrieval time (median) |
|---|---|---|---|---|---|
| Personal documents (synthetic: policies, tax returns, bills, bank statement) | 57 | 0.72 | 0.88 | 3,974 | 3.7 s |
| EManual: Samsung S10 manual | 50 | 0.78 | 0.86 | 511 | 1.9 to 2.4 s |
| EManual: Samsung Smart TV manual | 41 | 0.34 | 0.61 | 916 | 2.9 to 7.0 s |

What these show, and what is being changed because of them (details in
[docs/DESIGN.md](docs/DESIGN.md)):

- The default reranker reads only 512 tokens per chunk, so on whole-document chunks it is
  no better than vector order. A reranker reading 1,024 tokens lifts "gold document first"
  on personal documents from 0.72 to 0.91, but takes about a minute per question on an
  8 GB laptop. Next step: shorter search units, with whole small documents still given to
  the LLM.
- Short keyword questions on the TV manual miss in vector search; hybrid keyword (BM25)
  search is planned.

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
├── tests/                # Unit tests (226 tests, no external dependencies)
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
