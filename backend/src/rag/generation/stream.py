"""SSE event generator for /api/query.

Emits, in order:
    event: status      data: {"phase": "retrieving"}
    event: status      data: {"phase": "generating"}
    event: citations   data: [{...}, ...]
    event: token       data: {"text": "..."}            (many)
    event: cost        data: {"input_tokens": ..., "output_tokens": ..., "usd": ...}
    event: done        data: {}
    event: error       data: {"message": "..."}         (on failure)
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator

import tiktoken
from openai import AsyncOpenAI
from sqlalchemy.ext.asyncio import AsyncSession

from rag.config import get_settings
from rag.generation.prompts import SYSTEM_PROMPT, build_user_prompt
from rag.observability.cost import estimate_cost, sum_costs
from rag.observability.logging import get_logger
from rag.retrieval.hybrid import hybrid_search

log = get_logger(__name__)

_ENCODER = tiktoken.get_encoding("cl100k_base")


def _event(name: str, data: object) -> dict[str, str]:
    """Format an SSE event for sse_starlette."""
    return {"event": name, "data": json.dumps(data)}


async def stream_answer(
    session: AsyncSession,
    client: AsyncOpenAI,
    question: str,
) -> AsyncIterator[dict[str, str]]:
    """Run retrieval + generation, yielding SSE events end-to-end."""
    settings = get_settings()
    started = time.perf_counter()

    try:
        yield _event("status", {"phase": "retrieving"})

        chunks = await hybrid_search(session, client, question)
        citations_payload = [c.to_dict() for c in chunks]
        yield _event("citations", citations_payload)

        # Embedding cost for the query (one call, input only).
        # Use tiktoken to estimate; the actual usage is reported via the LLM call.
        query_embed_tokens = len(_ENCODER.encode(question))
        embed_cost = estimate_cost(
            settings.embedding_model, input_tokens=query_embed_tokens
        )

        if not chunks:
            yield _event(
                "token",
                {
                    "text": "I don't have that in the FastAPI docs I've indexed. "
                    "Try asking about a topic from the FastAPI tutorial or guide."
                },
            )
            yield _event(
                "cost",
                {**sum_costs([embed_cost]), "latency_ms": int((time.perf_counter() - started) * 1000)},
            )
            yield _event("done", {})
            return

        yield _event("status", {"phase": "generating"})

        user_prompt = build_user_prompt(question, chunks)
        log.info(
            "query",
            question=question,
            chunk_count=len(chunks),
            top_scores=[round(c.score, 4) for c in chunks[:3]],
        )

        stream = await client.chat.completions.create(
            model=settings.generation_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            stream=True,
            stream_options={"include_usage": True},
            temperature=0.2,
        )

        input_tokens = 0
        output_tokens = 0
        async for event in stream:
            if event.choices:
                delta = event.choices[0].delta.content if event.choices else None
                if delta:
                    yield _event("token", {"text": delta})
            if getattr(event, "usage", None):
                input_tokens = event.usage.prompt_tokens
                output_tokens = event.usage.completion_tokens

        gen_cost = estimate_cost(
            settings.generation_model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
        totals = sum_costs([embed_cost, gen_cost])
        latency_ms = int((time.perf_counter() - started) * 1000)
        log.info(
            "query_complete",
            latency_ms=latency_ms,
            input_tokens=totals["input_tokens"],
            output_tokens=totals["output_tokens"],
            usd=totals["usd"],
        )
        yield _event("cost", {**totals, "latency_ms": latency_ms})
        yield _event("done", {})

    except Exception as exc:
        log.exception("query_failed", error=str(exc))
        yield _event("error", {"message": "Generation failed. Please retry."})
