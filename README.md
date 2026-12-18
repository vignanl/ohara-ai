# Mimamsa

**Ask anything about your files.**

Mimamsa is a local-first document intelligence system built on a Retrieval-Augmented Generation (RAG) pipeline. Upload your PDFs, spreadsheets, contracts, or any supported document, then ask questions in plain English — it retrieves the relevant context and generates a grounded answer. Everything runs on your machine; no data leaves unless you configure a cloud LLM.

---

## Architecture

```
                         ┌──────────────┐
                         │   Web UI /   │
                         │   REST API   │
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

Ingest:  File → Converter → EnrichmentPipeline → TieredChunker → Embedder → ChromaDB + SQLite
Query:   Query → Router 1 (retrieval) → Router 2 (synthesis) → LLM (prose or code-gen)
```

### Ingest pipeline

1. **Converter** — converts each file format to a canonical hybrid Markdown with ```` ```mimamsa-table ```` fences for tabular data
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
git clone https://github.com/<your-username>/mimamsa.git
cd mimamsa

# 2. Create virtual environment and install
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 3. Configure (defaults work out of the box with Ollama)
cp .env.example .env

# 4. Start Ollama (if not already running)
ollama serve &

# 5. Start the server
uvicorn mimamsa.server.app:app --host 0.0.0.0 --port 8042 --reload
# → http://localhost:8042
```

Open `http://localhost:8042` in your browser, upload a document, and start asking questions.

---

## Configuration

Copy `.env.example` to `.env` and set the variables you need:

```bash
# LLM provider: ollama | anthropic | openai
MIMAMSA_LLM_PROVIDER=ollama
MIMAMSA_LLM_MODEL=llama3.2:3b

# Embedding provider: ollama | openai
MIMAMSA_EMBEDDER_PROVIDER=ollama
MIMAMSA_EMBEDDER_MODEL=nomic-embed-text

# Ollama server (if not on localhost)
MIMAMSA_OLLAMA_BASE_URL=http://localhost:11434

# API keys (only needed for cloud providers)
MIMAMSA_ANTHROPIC_API_KEY=
MIMAMSA_OPENAI_API_KEY=

# Chunking
MIMAMSA_CHUNK_SIZE=512
MIMAMSA_CHUNK_OVERLAP=64

# Tier thresholds (prose tokens)
MIMAMSA_TIER1_TOKENS=2000
MIMAMSA_TIER2_TOKENS=8000

# Vector store
MIMAMSA_CHROMA_DIR=./data/chroma

# SQLite sidecar (doc index + conversation memory)
MIMAMSA_SQLITE_PATH=./data/mimamsa.db

# Server
MIMAMSA_SERVER_HOST=0.0.0.0
MIMAMSA_SERVER_PORT=8042
```

### Using Anthropic Claude

```bash
MIMAMSA_LLM_PROVIDER=anthropic
MIMAMSA_LLM_MODEL=claude-haiku-4-5-20251001
MIMAMSA_ANTHROPIC_API_KEY=sk-ant-...
```

### Using OpenAI

```bash
MIMAMSA_LLM_PROVIDER=openai
MIMAMSA_LLM_MODEL=gpt-4o-mini
MIMAMSA_EMBEDDER_PROVIDER=openai
MIMAMSA_EMBEDDER_MODEL=text-embedding-3-small
MIMAMSA_OPENAI_API_KEY=sk-...
```

---

## REST API

### Ingest a document

```bash
curl -X POST http://localhost:8042/api/ingest \
  -F "file=@your_document.pdf"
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

The unit test suite covers converters, chunking, enrichment, retrieval routing, synthesis routing, table code-gen, sandbox execution, SQLite doc index, conversation memory, and query dispatch (187 tests).

---

## Retrieval Benchmarks

Mimamsa is evaluated against the **EManual benchmark** — 73 QA pairs from Samsung device manuals. This is a realistic proxy for personal document RAG: structured prose, domain-specific vocabulary, short factual questions.

**Results as of 2026-05-18:**

| System | Config | R@5 | P@5 | MRR | S10 R@5 | TV R@5 |
|---|---|---|---|---|---|---|
| Mimamsa | no-reranker | 0.59 | 0.12 | 0.42 | 0.72 | 0.42 |
| Mimamsa | bge-reranker-base | **0.67** | 0.13 | **0.56** | **0.82** | 0.48 |
| Khoj | vector-only | 0.67 | 0.15 | 0.57 | 0.78 | **0.55** |

- Mimamsa with reranker **ties Khoj** on overall Recall@5 (0.67)
- Mimamsa **wins on structured content** (S10 manuals: 0.82 vs 0.78)
- Khoj wins on shorter, informal content (TV remote: 0.55 vs 0.48)

**Thresholds:** broken < 0.65 | acceptable 0.65–0.79 | solid 0.80+

### Running evals yourself

```bash
# One-time: download benchmark data
bash evals/download_eval_data.sh

# Mimamsa retrieval eval (~30 min, requires Ollama)
python evals/eval_retrieval.py

# Khoj comparison eval (requires Khoj running via Docker — see evals/README.md)
python evals/eval_khoj.py

# View all results
python evals/show_results.py
```

See [evals/README.md](evals/README.md) for the full eval guide, Docker setup instructions, and metric definitions.

---

## Project Structure

```
mimamsa/
├── mimamsa/              # Core library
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
│   └── store/            # ChromaVectorStore + SQLiteDocIndex
├── tests/                # Unit tests (187 tests, no external dependencies)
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
from mimamsa import build_ingestion_pipeline, build_query_pipeline
from mimamsa.config import MimamsaConfig
from mimamsa.sources.local import LocalFileSystemSource

config = MimamsaConfig.from_env()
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

MIT
