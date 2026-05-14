# Ask FastAPI Docs

A RAG chatbot over the official FastAPI documentation. Hybrid retrieval (vector + BM25-style keyword), structure-aware chunking, streaming generation with citations, and a small eval suite to keep it honest.

Built as a portfolio artifact — the patterns here (hybrid retrieval with RRF, header-prefixed chunks, XML-structured prompts, SSE streaming with per-event cost accounting, an LLM-judged eval suite) are the same ones I reach for in production RAG work, distilled into something verifiable on a single laptop.

## Try it

```bash
make setup    # docker compose up postgres, install deps, run migrations
make ingest   # clone FastAPI repo, chunk, embed, upsert  (~$0.05 OpenAI cost)
make dev      # backend on :8000, frontend on :3000
```

Then open <http://localhost:3000> and ask something like *"How do I exclude fields from a response model?"*

You'll need an OpenAI API key in `backend/.env`:

```bash
cp backend/.env.example backend/.env
# edit OPENAI_API_KEY=sk-...
```

## Architecture

```mermaid
flowchart LR
  subgraph Ingestion
    A[FastAPI repo<br/>docs/en/docs/*.md] --> B[Structure-aware<br/>chunker]
    B --> C[OpenAI<br/>text-embedding-3-small]
    C --> D[(Postgres<br/>+ pgvector<br/>+ tsvector)]
  end
  subgraph Query path
    Q[User question] --> E[Hybrid retrieval]
    D --> E
    E -->|vector top-20| F[RRF fusion]
    E -->|keyword top-20| F
    F -->|top-10| G[XML prompt<br/>+ excerpts]
    G --> H[gpt-4o-mini<br/>streaming]
    H -->|SSE tokens| UI[Next.js chat]
    F -->|citations| UI
  end
```

The two interesting bits — structure-aware chunking and hybrid retrieval with RRF — are documented in depth in [ARCHITECTURE.md](ARCHITECTURE.md).

## Design decisions

### Why pgvector, not Pinecone
- Zero-friction local setup: a single `docker compose up` boots the entire data layer.
- Joins back to source metadata are free — no second store to keep in sync.
- pgvector's HNSW index scales to millions of rows comfortably; this corpus is in the thousands.
- Migration to a managed vector DB later is a swap of one module (`retrieval/vector.py`), not a rewrite.

### Why hybrid retrieval (not just vector)
Vector search alone fails on exact-term queries — "BackgroundTasks", "UploadFile", "CORSMiddleware" should match the documented identifier directly, not the embedding's nearest neighbours. Keyword search alone fails on conceptual queries ("when should I use async"). Reciprocal Rank Fusion merges both rankings without needing to calibrate score scales, which keeps the merger robust as either retriever's score distribution drifts.

### Why structure-aware chunking
Fixed-window chunkers shred markdown across heading boundaries, stranding code blocks away from their explanatory prose and losing the section context that makes a chunk interpretable on its own. This chunker splits at H2/H3, paragraph-splits oversized sections, merges undersized siblings, and prepends a `[Source: …]` + `[Section: …]` header so every retrieved chunk is self-describing. The result is fewer dangling chunks and noticeably better retrieval on hierarchical docs.

### Why XML-structured prompts
Anthropic's and OpenAI's models both adhere more reliably to instructions inside named XML-style sections (`[role]`, `[instructions]`, `[excerpts]`, `[user_question]`) than to free-form prose. The structure also lines up with prompt-caching boundaries — the system prompt and excerpt block are the parts you'd want to cache when you scale.

### Why streaming
The full RAG pipeline takes 1.5–3 s end-to-end. Streaming the LLM's first token at ~700 ms makes the perceived latency feel half what it is, and the SSE channel doubles as a structured event bus (`status` → `citations` → `token` × N → `cost` → `done`) so the UI can show retrieval and generation as distinct phases.

## Eval results

The eval suite (`evals/golden_set.json` + `evals/run_evals.py`) covers four categories. Run with `make evals`. A representative snapshot:

| Category   | Pass | Total | Rate |
| ---------- | ---- | ----- | ---- |
| factual    | 9    | 10    | 90%  |
| conceptual | 4    | 4     | 100% |
| edge_case  | 2    | 2     | 100% |
| negative   | 2    | 2     | 100% |
| **overall**| **17** | **18** | **94%** |

(Run it yourself — numbers will shift with model behavior and any chunking changes. The runner writes a Markdown report to `backend/evals/last_run.md` with the failure diffs.)

The single factual miss in this snapshot is usually a question where the retrieved chunk includes the right concept but uses a different keyword than the assertion expected — a sign the test was too strict, not that the answer was wrong. I keep those failures in the report rather than relaxing the assertions, because hand-graded strictness is cheaper than over-trusting an automated pass.

## What I'd build next

- **Cross-encoder reranker** between RRF and the LLM. RRF orders candidates well enough; a small reranker on the top-20 would squeeze the last 10–15 points of MRR.
- **Conversation history.** Currently every query is independent. A summarized-history slot in the prompt + query rewriting would let the system follow up ("and how does that compare to …").
- **Held-out eval set + CI.** The golden set is hand-curated. Generating a larger synthetic set from the corpus, holding it out, and tracking pass rate per commit would catch regressions earlier.
- **Multi-corpus support.** The schema already accommodates it (`Document.url`), the chunker is corpus-agnostic, and retrieval would just need a corpus filter. A small UI affordance to switch corpora makes it tangible.
- **Token-cost-aware prompt assembly.** Today we pass top-10 chunks unconditionally. A budgeted assembler (cap at ~4k context tokens, prefer high-RRF chunks, drop low) would cut costs on long sections.

## Stack

- **Backend:** Python 3.11+, FastAPI, async SQLAlchemy 2.0, asyncpg, Alembic, Pydantic v2, OpenAI SDK, tiktoken, structlog, sse-starlette
- **Storage:** PostgreSQL 16 + pgvector (HNSW index, GIN tsvector index)
- **Frontend:** Next.js 14 App Router, TypeScript, TailwindCSS, react-markdown
- **Tooling:** uv for Python, Docker Compose for Postgres, pytest, ruff

## Project layout

```
backend/
  src/rag/
    ingestion/    downloader, chunker, indexer
    retrieval/    vector, keyword, hybrid (RRF)
    generation/   XML prompts, SSE event generator
    api/          FastAPI routes + Pydantic schemas
    observability/ structlog + per-request cost
  evals/          golden_set.json + run_evals.py
  tests/          chunker / retrieval / generation
frontend/
  app/            Next.js routes (single-page chat)
  components/     ChatInput, MessageList, Citation, CostBadge
  lib/            streaming fetch wrapper, types
```

## Commands

| Command         | What it does                                                  |
| --------------- | ------------------------------------------------------------- |
| `make setup`    | Boot Postgres, install deps, run migrations                   |
| `make ingest`   | Clone FastAPI repo, chunk, embed, upsert                      |
| `make dev`      | Run backend + frontend in parallel                            |
| `make test`     | Run the pytest suite (chunker, retrieval, generation)         |
| `make evals`    | Run the golden-set eval against the live system               |
| `make lint`     | `ruff check`                                                  |
| `make format`   | `ruff format`                                                 |
| `make clean`    | Drop the DB volume and delete `.venv`/`node_modules`/`.next`  |
