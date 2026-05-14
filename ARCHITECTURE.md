# Architecture

This document goes deeper on the two pieces that determine retrieval quality: the chunker and the hybrid retriever. The rest of the system (FastAPI routes, SSE streaming, Next.js UI) is intentionally boring; these two decide whether the answers are any good.

## Chunking: structure-aware, header-prefixed

### The problem with fixed-window chunkers
A 512-token sliding window over `tutorial/path-params.md` does three things wrong:

1. **Splits across heading boundaries.** A chunk ends up half-inside one section's prose and half-inside another's. The retrieved excerpt is incoherent.
2. **Strands code blocks from their explanation.** The prose that introduces a code sample lands in one chunk; the code lands in the next. Either retrieves alone, neither is useful.
3. **Loses context.** A chunk reading *"You can declare it with a default of `None`..."* is meaningless without knowing the surrounding section is *"Query Parameters > Optional Parameters."*

### The approach
[`ingestion/chunker.py`](backend/src/rag/ingestion/chunker.py) does five things in order:

1. **Parse heading structure, code-fence-aware.** A regex over markdown lines finds `^#{1,6}\s+...` headings, but we track whether we're inside a `\`\`\`` fence so `# this is a comment` in Python code doesn't fool us into starting a new section.
2. **Flatten to sections with ancestor paths.** Each heading's `Section` records its `level`, its `heading`, and its `path` — the list of ancestor headings up to and including itself. A stack pops shallower ancestors when a sibling appears.
3. **Drop heading-only sections.** Container headings with no body of their own (only sub-sections) don't need their own chunk.
4. **Split oversized, merge undersized.** Sections over `chunk_max_tokens` (600 by default) are split at paragraph boundaries; a single paragraph that still exceeds the budget is split at sentence boundaries, with a tiktoken-based hard slicer as a last resort. Sections under `chunk_min_tokens` (150) are merged forward with the next piece **only if** they share at least the first heading of the section path — so we don't accidentally merge "Path Parameters" content into "Query Parameters."
5. **Prepend a context header.** Every chunk gets:

   ```
   [Source: {document.title}]
   [Section: {section_path}]

   {body}
   ```

   This is the single highest-impact change in the chunker. It makes the embedded text self-describing — vector search now matches "section is about Pydantic validation" as well as the body content — and it gives the LLM a clean anchor to cite from without having to infer hierarchy.

### Token budgets, explained
The defaults (max 600, min 150) come from two pressures: `text-embedding-3-small`'s sweet spot for chunk sizes is empirically in the 200–800 range, and `gpt-4o-mini` at top-k=10 can comfortably accommodate the resulting ~6k token excerpt block while leaving room for the answer.

### What the tests cover
`tests/test_chunker.py` covers the seven properties that mattered most:
- header prepended to every chunk
- section path reflects the hierarchy
- oversize sections do split
- undersize siblings do merge
- a `# comment` inside a code fence does **not** trigger a section break
- chunk indices are sequential
- `token_count` is consistent with `tiktoken`

These are the things that, when broken, silently degrade retrieval — they're worth their own tests.

## Retrieval: vector + keyword, fused with RRF

### Why hybrid
The corpus contains both *concept* questions ("when should I use async") and *symbol* questions ("how do I use `BackgroundTasks`"). These two question types stress retrieval differently:

| Query type | Embedding (semantic)              | Keyword (BM25/tsvector)     |
| ---------- | --------------------------------- | --------------------------- |
| Conceptual | strong — matches paraphrase       | weak — no shared tokens     |
| Symbol     | adequate — but rivals can score equally | strong — exact identifier match dominates |

Running both retrievers and merging their results recovers symbol queries (which vector search blurs across all background-task-shaped chunks) without sacrificing conceptual queries.

### Why Reciprocal Rank Fusion (not a learned reranker, not weighted score blending)
- **Score scales differ wildly.** Cosine similarity is in [0, 2]; ts_rank is in roughly [0, 1] but with very different distributions per query. Picking a linear combination that works for one query family ruins another. RRF normalizes by **rank**, not score, so it's robust to that.
- **No tuning.** RRF has a single parameter `k` (60 in the literature, used here). There's nothing to train.
- **Cheap.** It's a single hash-map pass per merge.

The formula, applied identically to both rankings:

```
rrf(d) = Σ over rankings r of  1 / (k + rank_r(d))
```

where rank is 1-indexed. The implementation lives in [`retrieval/hybrid.py`](backend/src/rag/retrieval/hybrid.py); the test suite in `tests/test_retrieval.py` covers the key invariants (a chunk appearing high in both rankings beats one appearing only in one; a chunk appearing in only one ranking is still included; top-k is respected).

### Candidate counts
We pull 20 from each retriever and fuse to top-10 for the LLM. The over-fetch matters: most queries have one retriever producing the right answer in its top-5 and the other producing it somewhere in 6–20 — fusing at 20 catches both. Pulling 10 from each loses about 15% of the right-answer hits in my testing.

### Why HNSW (not IVFFlat)
HNSW gives near-exact recall at low query latency without needing to choose a `lists` parameter that depends on dataset size. The cost is slower inserts (irrelevant for an offline ingestion pipeline) and higher RAM (irrelevant at this scale). The index parameters (`m=16, ef_construction=64`) are the pgvector documentation defaults; they're a fine starting point and we have no evidence to tune them yet.

### Why a generated tsvector column (not a separate FTS index over content)
`tsvector` is computed and stored at write time (`Computed("to_tsvector('english', content)", persisted=True)`), so the GIN index can stay current without an after-the-fact background job. The `content` column already contains the header (`[Source: …]`, `[Section: …]`), so the tsvector picks up document and section titles as searchable tokens — which is exactly what we want for symbol queries.

## Generation: XML-structured prompt, streaming

### Prompt shape
The system prompt is six labeled blocks (`[role]`, `[instructions]`, `[output_format]`) and the user prompt adds two more (`[excerpts]`, `[user_question]`). Each excerpt is wrapped in:

```xml
<excerpt index="1" source="Path Parameters" section="Tutorial > Path Parameters">
[Source: Path Parameters]
[Section: Tutorial > Path Parameters]

…body…
</excerpt>
```

The XML-style tags give the model a stable structure to attend to — it cites by `index` and the answer reliably stays grounded to the excerpts even when the user's question drifts off-topic.

### Streaming via SSE
[`generation/stream.py`](backend/src/rag/generation/stream.py) is an async generator that yields six event types in a fixed order:

1. `status: retrieving`
2. `status: generating` (after retrieval, before first LLM token)
3. `citations` (the full citation list, before any token)
4. `token` × N (the LLM's streamed deltas)
5. `cost` (final token usage + USD + latency)
6. `done`

The frontend renders citations as soon as event 3 arrives — so the user sees what the system *will* answer from before any text appears. This matters for trust as much as for perceived speed.

### Error handling
Generation is wrapped in a try/except that emits an `error` event on the SSE stream rather than dropping the connection. The frontend renders this as an inline error in the assistant bubble. There's no automatic retry; this is a UX call, not a robustness one — the user knows immediately and can re-ask.

## What's intentionally simple

- **No conversation memory.** Each query is independent. A multi-turn UX adds query rewriting, history summarization, and a new failure mode where the rewriter loses the user's intent. Out of scope for v1.
- **No reranker.** A cross-encoder between RRF and the LLM would help, but the gain is incremental on top of solid hybrid retrieval. Worth adding once a held-out eval set exists to measure against.
- **Single corpus.** The schema already supports multiple corpora (`Document.url`), but multi-corpus changes the UI shape and the prompt ("which corpus is authoritative?"). Saving for later.
- **No rate limiting / auth.** This is a demo. Production add-ons are listed in the README under "What I'd build next."

## Layered separation

```
ingestion ─→  retrieval ─→  generation ─→  api ─→  frontend
   │            │              │
   └─ models ─→ models ─→ chunks/excerpts → wire format
```

Each layer depends only on the layer below it and on `models` + `config`. The retrieval layer doesn't know about LLMs; the generation layer doesn't know about Postgres. The dependency graph is acyclic, which makes everything (tests included) trivial to mock at any boundary.
