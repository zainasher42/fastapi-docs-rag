"""Hybrid retrieval: vector + keyword merged via Reciprocal Rank Fusion."""

from __future__ import annotations

import asyncio

from openai import AsyncOpenAI
from sqlalchemy.ext.asyncio import AsyncSession

from rag.config import get_settings
from rag.retrieval.keyword import keyword_search
from rag.retrieval.types import RetrievedChunk
from rag.retrieval.vector import embed_query, vector_search


def reciprocal_rank_fusion(
    rankings: list[list[RetrievedChunk]],
    k: int,
    top_k: int,
) -> list[RetrievedChunk]:
    """Merge multiple rankings via RRF.

    Standard formula: rrf(d) = sum over rankings r of 1 / (k + rank_r(d))
    where rank is 1-indexed. Returns the top_k merged chunks with their RRF
    score in the .score field. Identity is by chunk_id.
    """
    scores: dict[str, float] = {}
    chunks_by_id: dict[str, RetrievedChunk] = {}

    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            key = str(chunk.chunk_id)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            # Keep the first seen instance — they're identical except for score.
            chunks_by_id.setdefault(key, chunk)

    merged = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    return [
        # Replace per-method score with the RRF score for downstream display.
        RetrievedChunk(
            chunk_id=chunks_by_id[key].chunk_id,
            document_id=chunks_by_id[key].document_id,
            document_title=chunks_by_id[key].document_title,
            document_url=chunks_by_id[key].document_url,
            section_path=chunks_by_id[key].section_path,
            content=chunks_by_id[key].content,
            score=score,
        )
        for key, score in merged
    ]


async def hybrid_search(
    session: AsyncSession,
    client: AsyncOpenAI,
    query: str,
    candidates_per_method: int | None = None,
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """Run vector and keyword searches in parallel and fuse them with RRF."""
    settings = get_settings()
    cand = candidates_per_method or settings.retrieval_candidates_per_method
    top = top_k or settings.retrieval_top_k

    query_embedding = await embed_query(client, query)
    vector_results, keyword_results = await asyncio.gather(
        vector_search(session, query_embedding, top_k=cand),
        keyword_search(session, query, top_k=cand),
    )

    return reciprocal_rank_fusion(
        [vector_results, keyword_results],
        k=settings.rrf_k,
        top_k=top,
    )
