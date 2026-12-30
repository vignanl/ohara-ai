# Ohara: design and architecture

Status: 2026-12-25. The code is the source of truth. Where this file and
the code disagree, the code wins and this file should be fixed. Sections marked
**Proposed** are not built.

---

## 1. What Ohara is for

Ohara answers questions about a person's own documents, on their own machine, with
citations to the passages it used.

**Whose documents.** One person or a family. The documents are the ones a household
keeps: insurance policies, tax returns, electricity and phone bills, bank statements,
payslips, receipts, warranties, product manuals, notes. Formats: PDF, XLSX, CSV, DOCX,
PPTX, EPUB, HTML, TXT and Markdown.

**How documents arrive.** They already live in folders on the user's machine (Downloads,
a scans folder, a synced cloud folder). Ohara does not ask the user to upload anything.
It watches the folders it is given and keeps its index in step with them: new files are
indexed, edited files re-indexed, moved files re-pointed, deleted files removed.

**What people ask.**

| Kind | Example | What a good answer needs |
|---|---|---|
| Exact lookup | "What is the policy number of Suresh's health insurance?" | One value, exactly as written, from the right document |
| Explanation | "Does my policy cover pre-existing diseases, and after how long?" | A clause or two, read in context |
| Summary | "Summarise my HDFC policy" | The whole document, in order |
| Aggregation | "How much did I spend on electricity in the last 6 months?" | Numbers from several bills or table rows, computed, not guessed |
| Conversation | "Thanks", "what can you do?" | No retrieval |

**Constraints that shape every decision.**

- **Private by default.** Documents, embeddings and answers stay on the machine. Cloud
  models are opt-in and are used by the project only to measure quality (section 9).
- **Ordinary hardware.** The baseline is an 8 GB laptop. Defaults must work there; bigger
  machines (16 GB, a 24 GB GPU box) get better settings, not a different product.
- **Most personal documents are short.** A bill is one page, a tax return two or three.
  Long documents (policies with terms and conditions, manuals, statements for a full
  year) are the minority, but they exist and are where the hard questions are.

## 2. Principles

1. **Quality comes from the pipeline, not from a bigger model.** Most users will run a
   small or medium local model. The aim is to bring that model's answers as close as
   possible to a frontier model's, using conversion, chunking, retrieval, reranking,
   context assembly and deterministic computation.
2. **Measure before and after.** Every change to the pipeline is judged by the eval harness
   (section 9). Every number in the README or an article comes from a run recorded in
   `evals/results.jsonl`.
3. **Simple, embedded storage.** No servers to run besides Ollama: ChromaDB and SQLite are
   files on disk.
4. **Configured by environment variables.** Providers, models and thresholds are `OHARA_*`
   settings, so the same code runs on a laptop or a GPU box.

## 3. Architecture overview

```
 Folders on disk ──► FolderSync ──► IngestionPipeline ─────────────────────────────┐
 (OHARA_DOCS_DIRS)    new/edited/     Converter → Enrichment → SmallToBigSplitter   │
                      moved/deleted   → Embedder (Ollama nomic-embed-text)          │
                                                                                    ▼
                                                        ChromaDB (search units + vectors)
                                                        SQLite   (read units, one row per
                                                                  document, conversation memory)
                                                                                    │
 REST API (FastAPI) ──► QueryPipeline ◄─────────────────────────────────────────────┘
 /api/query            Router 1: lookup | summary | conversational
 /api/documents        Retrieve: search units → rerank → their read units, to a budget
 /api/sync             Router 2: extractive | descriptive | aggregative
 /api/ingest           Answer: LLM prompt, or pandas code-gen for tables
```

| Component | Built | Default |
|---|---|---|
| Server | FastAPI, `ohara-server` | port 8042 |
| Document ID | sha256 of file content (deduplicates copies) | |
| Converters | own converters to "hybrid Markdown" with ```` ```ohara-table ```` JSON fences | |
| Embedder | Ollama or OpenAI | `nomic-embed-text` |
| Vector store | ChromaDB, persistent | `./data/chroma` |
| Chunking | search small, read whole (`small2big`), or `tiered` | `small2big` |
| Document index, read units | SQLite sidecar | `./data/ohara.db` |
| Reranker | sentence-transformers cross-encoder, or none | `BAAI/bge-reranker-base`, CPU |
| LLM | Ollama, Anthropic, or any OpenAI-compatible server | `llama3.2:3b` |
| Memory | SQLite conversation history | last 6 messages |

## 4. Ingest

**Folder sync** (`ohara/sync.py`). At startup and every `OHARA_SYNC_INTERVAL` seconds:

| Change on disk | What Ohara does |
|---|---|
| New file | Ingest |
| Edited file | Ingest the new content, remove the old version |
| Moved or renamed | Same sha256: update the stored path only, no re-embedding |
| Deleted | Remove chunks from ChromaDB first, then the SQLite record |

Size and mtime decide whether a file must be re-read. A missing folder (unmounted drive)
keeps its documents. Unreadable files are not treated as deleted. Hidden files and Office
lock files are ignored. One write lock serialises all writers (sync, `/api/ingest`).

**Pipeline** (`ohara/pipeline/ingest.py`):

1. **Convert** each file to hybrid Markdown: prose as Markdown, tables as JSON in
   `ohara-table` fences, one `HybridPage` per PDF page or spreadsheet sheet.
2. **Enrich**: document category (payslip, invoice, contract, report, receipt, form,
   other), first date, key phrases. Stored on the SQLite record.
3. **Chunk** with the size-aware strategy (section 5).
4. **Embed** each chunk's prose, with table fences stripped.
5. **Store** chunk text (tables included) and vectors in ChromaDB; the document record in
   SQLite.

## 5. Chunking: the size-aware (hybrid) strategy

This is the central design decision.

### Why

Splitting a short document into small chunks loses the context that makes a fact
meaningful. On a bill or a tax form, a value is only useful together with its label, the
account holder's name and the period it covers, and those are often far apart on the page.
A small chunk that holds "Rs. 33,571" but not "total premium including GST" or "Suresh
Pillai" can be retrieved and still be useless, or be confused with the same field in
another person's document. Retrieving the right set of fragments is hard and lossy.

Most personal documents are short enough to read whole. So: **do not chunk small
documents; give the LLM the whole document. Chunk only documents too long to read whole,
and split them along their own structure (pages, headings), never through a table.**

### First version: tiered chunks (`ohara/chunker/tiered.py`, `OHARA_CHUNKING=tiered`)

| Tier | Rule | Chunks |
|---|---|---|
| T1 | under 2,000 prose words | the whole document as one chunk |
| T2 | under 8,000 prose words | one chunk per page or sheet |
| T3 | 8,000 prose words or more | split on headings; long prose split further (recursive, 512 words, 64 overlap); every table is its own chunk |

"Prose words" are whitespace-separated words with table fences removed
(`HybridDocument.prose_token_count`). The thresholds are `OHARA_TIER1_TOKENS` and
`OHARA_TIER2_TOKENS` (named "tokens", counted in words).

What this does to the evaluation documents (`evals/datasets/personal_in`):

| Document | Prose words | Tier | Tokens in its chunk(s) |
|---|---|---|---|
| Electricity bills (2) | 77 to 78 | T1 | ~900 each |
| Tax returns ITR-1/2/3 | 210 to 225 | T1 | 1,300 to 1,500 |
| Bank statement (XLSX, 3 sheets) | **16** | **T1** | **4,387** |
| Health policies (2, 14 pages) | ~3,440 | T2 | 14 pages of 140 to 1,070 |

### What the evals found in the tiered version (2026-12-18)

The strategy is right about what the LLM should read. The tiered implementation has four
problems at the **search** step, all measured:

1. **Size ignores tables.** The bank statement has 16 prose words and 4,387 tokens of
   table JSON, so it is "small" and becomes one chunk. A year of transactions would too.
2. **The embedding ignores tables.** Chunks are embedded with fences stripped, so the bank
   statement's vector describes 16 words. Its transactions are invisible to vector search.
3. **The reranker reads 512 tokens.** `bge-reranker-base` truncates each chunk at 512
   tokens, so it judges a 4,387-token document by its first eighth. On the personal set,
   the gold document is among the 20 vector candidates for 97% of questions but in the
   final top 5 for only 88%. The bank statement is first for 38% of its questions.
4. **One vector per long chunk dilutes it.** The ITR-2 never reaches the top 20 for an
   80D deduction question: the deduction is one line in a 1,450-token chunk.

And one cost at the **read** step: the median context is 3,444 tokens on the personal set
(712 on the manuals). On the 8 GB M1, `llama3.2:3b` reads prompts at about 175 tokens per
second, so that is about 20 seconds before the first word of the answer.

### As built: search small, read whole (`ohara/chunker/small2big.py`, default since 2026-12-25)

Keep the rule for what the LLM reads; change what is searched. Each document is split twice.

- **Read units** (what the LLM reads, stored in SQLite, table `read_units`): the whole
  document if it is up to `OHARA_READ_WHOLE_TOKENS` (3,000); otherwise one unit per page or
  sheet, and a page over `OHARA_MAX_READ_TOKENS` (2,000) is split on headings, then into
  prose pieces. Tables are never split. A tiny leftover (a heading, a line above a table)
  joins its neighbour.
- **Search units** (what is embedded and reranked, stored in ChromaDB): pieces of about
  `OHARA_SEARCH_UNIT_WORDS` (120) words cut from each read unit. Table rows are written out
  as `header: value; ...` lines, so transactions are searchable. Each unit starts with a
  label (`Document: <file> | Page 3` or `| Sheet: Transactions`) and points to its read
  unit by `parent_id`.
- **Sizes are estimated tokens with tables included** (3 characters per token, on the
  pessimistic side), so the bank workbook (about 4,000 estimated tokens) is read one sheet
  at a time instead of whole.
- **Query**: the top 30 search units (100 for summaries), plus the 10 best keyword (BM25)
  matches they missed, are reranked, filtered by the same
  vector-score thresholds as before, and replaced by their read units: each unit once, in
  the order of its best search unit, up to 5 units and `OHARA_CONTEXT_BUDGET` (4,000)
  estimated tokens. A unit that does not fit is skipped so a smaller one can still fit;
  the first is always kept. Summaries are put back in document order.
- **Documents far below the best one are left out of lookups**: if a document's best page
  scores under 5% of the top page, all its pages go. Search already ranked the right
  person's tax return first (0.775 against 0.007), but the 3B model still answered from the
  other one in the prompt. See "Leaving out weak documents" in section 9.
- **Consistency**: ingest writes read units before vectors; folder sync deletes both with
  the document. Read units do not store the file path; it comes from the search unit, which
  sync updates when a file moves.

What it does to the evaluation documents: bills and tax returns are one read unit each
(5 to 8 search units); the bank workbook is 4 read units (its 2,700-token transactions sheet
whole) and 10 search units; each 14-page policy is 14 read units and 44 search units.

**Measured** (commit 7a94944, harness v3, same embedder and reranker; counts of questions):

| | tiered | small2big | small2big + keyword (default) |
|---|---|---|---|
| personal_in (57): first / top 5 | 42 / 51 | 50 / 57 | 50 / 57 |
| personal_in unambiguous (39): first / top 5 | 34 / 36 | 38 / 39 | 38 / 39 |
| bank statement (8): first / top 5 | 4 / 5 | 8 / 8 | 8 / 8 |
| EManual (100): first / top 5 | 75 / 86 | 72 / 90 | 74 / 92 |
| EManual TV (50): first / top 5 | 36 / 43 | 32 / 44 | 33 / 45 |
| EManual (100): reached the reranker | 91 | 98 | 100 |
| Median context tokens (personal / EManual) | 3,974 / 729 | 3,832 / 986 | 3,712 / 992 |
| Retrieval time, median (personal / EManual) | 3.0 s / 2.7 s | 2.8 s / 1.7 s | 3.3 s / 2.0 s |

Against tiered, the default gains 6 personal questions in the top 5 and loses none, and gains
8 and loses 2 on the manuals. For first place it is clearly ahead only on personal documents
(11 gained, 3 lost); on the manuals it is even (7 gained, 8 lost) and slightly behind on TV.
Of the 7 personal questions not in first place, 6 are ambiguous ("this policy", with two
near-identical policies); the other is q_0041, a March bill outranked by the March bank
statement.

Not yet measured: answer quality (the model ladder), and the read-whole and budget
thresholds, which were set by reasoning, not tuned.

## 6. Query

**Router 1, retrieval strategy** (`ohara/pipeline/router.py`, keyword rules):

| Type | Retrieval | Example |
|---|---|---|
| lookup | vector top 30 + 10 keyword hits → rerank → up to 5 read units, vector score ≥ 0.45, minus documents far below the best one | "What is my monthly premium?" |
| summary | vector top 100 + 10 keyword hits → rerank → read units within the budget, score ≥ 0.35, restored to document order | "Summarise this policy" |
| conversational (≤ 2 words or a greeting) | none | "Thanks!" |

**Router 2, answer strategy** (`ohara/router/query_router.py`):

| Type | Path | Example |
|---|---|---|
| aggregative | LLM writes pandas code over the table fences, run in a subprocess sandbox with no environment variables, files, network or programs; falls back to prose on failure or an empty result | "How much did I spend on electricity?" |
| descriptive | structured summary prompt | "Explain the exclusions" |
| extractive | exact-extraction prompt | "When does the warranty expire?" |

The prompt asks the LLM to answer from the context, name the source document, and say
"I could not find this in your documents" otherwise.

**When to compute.** Words like "total" or "how many" are not enough: "What is the total
premium paid including GST?" is printed on the policy. They only lead to code-gen together
with a sign of several rows (plural records such as "invoices", "did I spend", "last 6
months"). Averages, rankings and comparisons always do. Before 2026-12-28 the words alone
decided, which sent 19 of the 57 personal_in lookups to code-gen. The rule is still
keyword-based, so unusual wording can be routed wrongly.

## 7. Storage

ChromaDB holds chunk text, metadata and vectors. SQLite holds one row per document
(path, sha256, size, mtime, tier, category, date, key phrases) and conversation history.
Deletes go vectors first, then the SQLite row, under the write lock; a crash between the
two leaves a document row without chunks, which the next sync removes.

**LanceDB (v0.2).** One embedded store for text, metadata and vectors would make deletes
atomic, add built-in BM25 hybrid search and versioned tables. It will be added behind the
store interface and adopted only if the harness shows it is better. Not part of v0.1.

## 8. Interfaces

- **Now:** REST API (`/api/query`, `/api/documents`, `/api/sync`, `/api/ingest`,
  `/api/health`), OpenAPI docs at `/docs`.
- **v0.1, planned:** an OpenAI-compatible endpoint (`/v1/models`, `/v1/chat/completions`
  with streaming and numbered citations) so **Open WebUI** is the chat UI, including on
  phones. Open WebUI sends the whole conversation, so Ohara will rewrite follow-up
  questions into standalone ones before retrieval.
- **v0.2:** an MCP server (`search_documents`, `get_document`) for MCP clients.

There is no upload path. Documents enter through the synced folders only.

## 9. Quality strategy and evaluation

### The gap to close

For any question, compare a local model's answer with a frontier model's. The difference
has two parts, and different levers close each:

- **Retrieval gap**: the frontier model with Ohara's retrieved context vs the frontier
  model given the right document directly. Closed by conversion, chunking, search,
  reranking and context assembly.
- **Model gap**: a local model vs the frontier model on the *same* context. Partly model
  size, but small models suffer most from long, noisy context, so a tight context narrows
  it; extracting key fields at ingest and computing over tables with code removes
  reasoning the small model would otherwise have to do.

### Levers, in the order the evidence points to

1. Search small, read whole (section 5). Built; personal_in first place 42 → 50 of 57.
2. Hybrid search: BM25 next to vectors, for exact terms. Built; a small gain (below).
3. Routing: send only real aggregations to code-gen. Built (section 6).
4. Converter fixes: form-like spreadsheets currently become verbose JSON with empty cells.
5. Query rewriting for follow-up questions.
6. A larger reranker: better on the manuals, too slow for an 8 GB laptop (below).

### Harness (`evals/run_eval.py`, harness v3)

- Indexes each dataset with the real ingest pipeline into throwaway stores and asks each
  question through `QueryPipeline.retrieve_context`, the same path the API uses.
- **Retrieval metrics**: rank of the gold document in the context (`doc_recall@1/@5`,
  MRR), gold document among the 20 vector candidates, whether the answer text lies within
  the first 512/1,024/2,048 context tokens, context size, retrieval time.
- **Answer metrics** (`--llm`, repeatable): each question is retrieved once and every
  model answers from the same context. A frontier model (`--judge`) grades each answer as
  correct, partial, incorrect or no answer against the reference; an exact-value check
  runs beside it.
- **Model ladder**: local small (8 GB), local medium (16 GB), local GPU-class (24 GB),
  cheap closed models, and frontier models as the ceiling. Cloud models are reached
  through OpenRouter for measurement only, on the synthetic and public datasets, never on
  real documents.

| Dataset | Documents | Questions |
|---|---|---|
| `personal_in` | 8 synthetic Indian household documents (policies, ITRs, bills, a bank statement) | 57, of which 18 are ambiguous (no name, two documents of the kind) and reported separately |
| `emanual` | Samsung S10 and Smart TV manuals, one file per section (706) | 100 |

### Corrected scores (harness v3, 2026-12-27)

An audit found wrong gold labels and matching bugs in harness v2 (listed in
`evals/README.md`). Section 5 has the corrected runs. The larger reranker, re-run on the
default setup (commit 7a94944):

| | bge-reranker-base (default) | bge-reranker-v2-m3, 512 tokens |
|---|---|---|
| personal_in (57): first / top 5 | 50 / 57 | 47 / 56 |
| EManual (100): first / top 5 | 74 / 92 | 79 / 97 |
| Retrieval time, median (personal / EManual) | 3.3 s / 2.0 s | 14.4 s / 8.8 s |

- On the manuals the larger reranker gains 6 questions in the top 5 and loses 1. That is a
  real possibility, not proof (sign test p = 0.13). On personal documents it is no better; the
  5 it moves out of first place are 4 ambiguous ones and q_0054, where the first document is
  one that also states a Star Health premium.
- At 4 to 5 times the time it stays off by default on an 8 GB laptop. It is the first thing
  to turn on with a GPU: all 100 gold sections now reach the reranker, so ranking is the only
  place retrieval still loses manual questions.

The embedder runs below, re-scored from their saved contexts with the corrected labels (same
91 manual questions as then; first / top 5): nomic 65 / 82, nomic with prefixes 66 / 84,
Qwen3 68 / 83, embeddinggemma 66 / 83. Still no clear winner, so nomic stays.

**The tables from here to the end of this section are harness v2** and are kept as a record.
Their EManual numbers are too low, mostly on TV, and q_0054 counts as a miss although the
document found first answers it.

### Baselines, tiered chunking (8 GB M1, bge-reranker-base; reproduced exactly at commit 28f7151)

The current default is measured in section 5.

| | personal_in | personal_in, unambiguous | EManual S10 | EManual TV |
|---|---|---|---|---|
| Gold document first | 0.72 | 0.86 | 0.78 | 0.34 |
| Gold document in top 5 | 0.88 | 0.89 | 0.86 | 0.61 |
| Gold document in vector top 20 | 0.97 | 0.97 | 0.88 | 0.73 |
| Answer within first 1,024 context tokens | 0.75 | 0.77 | 0.86 | 0.61 |
| Median context tokens | 3,444 | 5,001 | 511 | 916 |
| Retrieval time, median | 3.3 s | 3.3 s | 1.9 s | 2.9 s |

### Reranker sweep (commit 28f7151, 8 GB M1, CPU)

| | none (vector order) | bge-reranker-base, 512 tokens | bge-reranker-v2-m3, 1,024 tokens |
|---|---|---|---|
| personal_in: gold document first | 0.72 | 0.72 | **0.91** |
| personal_in: in top 5 | 0.90 | 0.88 | **0.96** |
| personal_in unambiguous: first | 0.83 | 0.86 | **0.97** |
| bank statement: first | 0.63 | 0.38 | 0.88 |
| EManual: gold section first | 0.48 | 0.58 | 0.59 |
| EManual TV: first | 0.29 | 0.34 | 0.34 |
| personal_in median context tokens | 3,049 | 3,444 | 6,287 |
| Retrieval time, median (personal / EManual) | 0.05 s / 0.05 s | 3.1 s / 3.7 s | **59 s / 14 s** |

What it shows:

- On personal documents the 512-token reranker is no better than no reranker, and worse
  on the bank statement (0.38 vs 0.63): it judges long chunks by their first 512 tokens.
- A reranker that reads 1,024 tokens lifts the first-place rate from 0.72 to 0.91. So the
  loss is truncation, as diagnosed in section 5.
- It costs a minute per question on an 8 GB laptop, and the context doubles. Not usable as
  a default. The fix was to make search units short enough that a small reranker reads
  them whole: search small, read whole (section 5) reaches 0.86 at 2.7 s.
- On the manuals, where sections are already short (median 107 tokens), the bigger
  reranker adds nothing (0.58 vs 0.59). The TV gap is a search problem: hybrid BM25.

All runs after the first were recorded as "dirty" because each run appends to the tracked
results log; no code changed between them. The harness now ignores that file.

The runs in this section used the personal documents before they were stamped "SYNTHETIC
(NOT REAL)" on every page. History was rewritten on 2026-12-20 to stamp them, so these runs
were recorded under earlier commit ids (noted in each `results.jsonl` record). A rerun on the
stamped documents (commit e12587d) gives the same overall accuracy (0.72 first, 0.88 in the
top 5); the stamp text raises the median context from 3,444 to 3,974 tokens.

### Embedder comparison (commit 6f59128, 8 GB M1, small2big, bge-reranker-base, no score cut-off)

Counts of questions. Every model except the first row runs with the query and document
prefixes it was trained with (`OHARA_EMBEDDER_PROMPTS=true`).

| | personal_in first / top 5 (of 57) | EManual vector top 20 (of 91) | of which TV (of 41) | EManual top 5 | EManual first | EManual ingest |
|---|---|---|---|---|---|---|
| nomic-embed-text, no prefixes (default) | 49 / 56 | 76 | 30 | 72 | 54 | 55 s |
| nomic-embed-text, prefixes | 49 / 56 | 75 | 27 | 73 | 55 | 57 s |
| qwen3-embedding:0.6b | 49 / 56 | **81** | **35** | 73 | **57** | 126 s |
| embeddinggemma | 49 / 56 | 80 | 32 | 72 | 55 | 66 s |

- personal_in cannot separate them: with 8 documents, all four give the same accuracy.
- On the manuals, Qwen3 finds the gold section for 6 questions nomic misses and loses 1.
  That is a small sample (91 questions), so it is a lead, not proof.
- Almost none of that gain reaches the LLM: top 5 moves from 72 to 73. The extra sections
  are found, then ranked out of the top 5 by the reranker, which is now the limit.
- Adding nomic's prefixes makes no clear difference (2 found, 3 lost in the top 20).
- Turning the score cut-off off changed nothing for nomic without prefixes.

The default stays nomic-embed-text: the reranker comparison below shows that a larger
reranker does not turn Qwen3's extra finds into better final results.

### Larger reranker on small search units (commit bcb3f37, 8 GB M1, CPU, 512 tokens, no score cut-off)

Counts of questions; the bge-reranker-base columns are the embedder runs above.

| | nomic + base (default) | nomic + v2-m3 | qwen3 + base | qwen3 + v2-m3 |
|---|---|---|---|---|
| personal_in: gold document first (57) | 49 | 48 | 49 | 47 |
| personal_in: in top 5 | 56 | 55 | 56 | 55 |
| EManual: gold section first (91) | 54 | 56 | 57 | 56 |
| EManual: in top 5 | 72 | 74 | 73 | 73 |
| EManual: in vector top 20 | 76 | 76 | 81 | 81 |
| Retrieval time, median (personal / EManual) | 4.4 s / 1.7 s | 10.7 s / 6.9 s | 4.5 s / 1.7 s | 18.9 s / 8.7 s |

- (Harness v2; the corrected scores above change this.) `bge-reranker-v2-m3` gives no measurable gain at 2 to 5 times the retrieval time.
  Compared question by question it wins and loses about equally (EManual top 5 with nomic:
  4 gained, 2 lost). The sets are small, so a gain of a few questions could go unseen.
- Its large lead in the sweep above came with long tiered chunks and a 1,024-token limit.
  With short search units the small reranker does about as well.
- It fixes q_0041 (a bill outranked by the bank statement). Every personal question it
  moves out of first place is an ambiguous one.
- Qwen3 puts 5 more manual sections in the vector top 20, but with v2-m3 it ends with 73 in
  the top 5 against nomic's 74.
- q_0054 fails in all four: it never reaches the vector top 20, so no reranker can fix it.

Defaults stay nomic-embed-text and bge-reranker-base.

### Keyword search next to vectors (commit efd1273, 8 GB M1, nomic, bge-reranker-base)

`OHARA_KEYWORD_TOP_K=10` adds the 10 best BM25 search units to the 30 vector hits, without
duplicates, before reranking. The index is an SQLite full-text table written and deleted with
the read units. Counts of questions, off → on:

| | personal_in (57) | EManual (91) |
|---|---|---|
| Gold document reached the reranker | 56 → 56 | 80 → 82 |
| Gold document in top 5 | 56 → 56 | 72 → 73 (2 gained, 1 lost) |
| Gold document first | 49 → 49 | 54 → 56 (2 gained, 0 lost) |
| Search units reranked, mean | 30 → 32.4 | 30 → 33.2 |
| Retrieval time, mean | 3.3 → 3.7 s | 1.8 → 2.0 s |

On by default since 2026-12-27: a small gain for about 12% more retrieval time; two
questions are not proof. It does not fix
q_0054: many units of the Star Health policy match its words better than the bank row does.

### Leaving out weak documents (2026-12-29, 8 GB M1, llama3.2:3b, checked against known values)

The small model sometimes answered about one person from another person's document, although
the right one was ranked first. Compared on prompts from the same retrieval. "Hidden" is 12
questions written before tuning and not used for it. The checker leaves some right answers
as "unclear", so the counts read by hand are given where they differ.

| | today | cut | cut + best page last |
|---|---|---|---|
| Hidden, person named (12) | 11 (12 by hand) | 12 | 11 (12 by hand) |
| personal_in, unambiguous (39) | 36 (37 by hand) | 36 (38 by hand) | 38 (39 by hand) |
| personal_in, ambiguous (18) | 13 | 12 | 8 |

- **The cut is small but cheap.** It fixes one wrong answer of 39 (Arjun's tax liability,
  taken from another person's return). One question is not proof; the shorter prompt is the
  other reason to have it.
- **Search scores are unchanged** (first / top 5: personal 50 / 57, EManual 74 / 92), and
  the median prompt is about a quarter shorter: 3,712 → 2,799 tokens and 992 → 748.
- **5% is a safe limit, not a tuned optimum.** On 157 questions it lost no needed document
  or answer; 10% lost one. A comparison of two people keeps both, but one tested example
  only narrowly (6.6%).
- **Putting the best page last was rejected.** It fixes the remaining wrong answer (q_0014,
  Kavitha's premium), but on questions that do not say whose document is meant, the model
  then more often leaves the top-ranked document for another.
- Labelling each page with its owner's name did not help on the tuning questions.

### Questions that fit several documents (2026-12-30, 8 GB M1, llama3.2:3b, answers read by hand)

"What is the current meter reading?" fits both electricity bills, and the model used to pick
one without saying so. The prompt now asks for each document's answer, by file name, when
nothing in the question says which document is meant: every telling word in it is found in
all the documents shown, or in none (`fits_several_documents` in `ohara/prompt/builder.py`).

| | rule applies | then right for every document shown |
|---|---|---|
| personal_in, ambiguous (18) | 12 | 10 of 12 |
| New vague questions (8) | 8 | 6 of 8 |
| personal_in unambiguous and the 24 person questions, several documents shown (23) | 1 | |
| New questions that name someone (6) | 0 | |

- **The code decides, not the model.** With the instruction always on, the 3B model added
  other people's figures to questions that named someone, and once credited one person's tax
  deduction to another.
- The rule was chosen after seeing the first and third rows; the new questions were written
  afterwards.
- The wrong answers: twice the same number of days for both policies, once an
  unrelated sentence, and once "not specified" because the page with the value was not
  among those retrieved.
- Only documents in the prompt are covered. "What is the gross total income?" lists two of
  the three tax returns, because all three together (about 4,245 tokens) exceed the
  4,000-token budget.
- An answer with several amounts is "unclear" to the value checker, so hit counts on the
  ambiguous slice fall although the answers are better. Compare models on the unambiguous
  slice.

## 10. Hardware tiers

| Machine | LLM | Reranker | Notes |
|---|---|---|---|
| 8 GB laptop (measured: M1) | 3B class, e.g. `llama3.2:3b` | `bge-reranker-base` on CPU, 3 s per query | Prompt reading ~175 tokens/s, so context size dominates latency. A reranker on the Apple GPU ran out of memory beside Ollama. Larger rerankers are too slow: in the sweep `bge-reranker-v2-m3` at 1,024 tokens took a median 59 s per personal-document question and 14 s per manual question; a probe of `Qwen3-Reranker-0.6B` took 62 s for 20 candidates (under heavy swap). |
| 16 GB (estimated, not measured) | 7 to 9B at Q4 | a larger reranker fits in memory and can use the GPU | Speed depends on chunk length: short search units keep reranking around a second. |
| 24 GB GPU box (planned: RTX 3090 Ti, Linux, Ollama on the LAN) | 20 to 35B class | any | Point `OHARA_OLLAMA_BASE_URL` at it. |

## 11. Roadmap

**v0.1** (public repo, one-command setup, real numbers):
1. ~~Chunking and context changes from section 5~~, ~~keyword search~~, ~~embedder and
   reranker comparison~~ done; next: a harder personal set with a held-out part.
2. OpenAI-compatible endpoint with citations; Open WebUI as the UI.
3. Follow-up question rewriting.
4. Docker Compose: Ohara, Ollama, Open WebUI.
5. README with measured numbers for each hardware tier.

**v0.2:** LanceDB backend behind the store interface, benchmarked against Chroma + SQLite,
and the article on it; hybrid BM25 if not done earlier; MCP server; Nextcloud (WebDAV) as
a document source.

**Later:** routing between local and cloud models with a privacy gate ("Log Pose"),
domain agents (warranties first).

## 12. Where earlier documents differ from the code

| Earlier document says | Code does |
|---|---|
| ms-marco cross-encoder (handoff) | `BAAI/bge-reranker-base`, configurable |
| Multi-turn query reformulation (handoff) | not built; planned for v0.1 |
| Docling for conversion (handoff) | own converters |
| PWA frontend (`mimamsa_spec.md`) | removed; Open WebUI planned |
| R@5 0.67 (`ROADMAP.md`, May 2026) | measured with a standalone chunker, not the shipping pipeline; superseded by section 9 |
| "bge-reranker-large is sub-second on M1" (`ROADMAP.md`) | a 568M reranker (`bge-reranker-v2-m3`) took 14 to 59 s per question on the 8 GB M1 |
| Chunk sizes in characters (`ROADMAP.md`) | in words |
