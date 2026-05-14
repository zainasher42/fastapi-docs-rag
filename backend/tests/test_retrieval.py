"""Tests for retrieval helpers that don't require Postgres."""

from __future__ import annotations

import uuid

from rag.retrieval.hybrid import reciprocal_rank_fusion
from rag.retrieval.types import RetrievedChunk


def _make(id_: int, title: str = "Doc") -> RetrievedChunk:
    chunk_id = uuid.UUID(int=id_)
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=uuid.UUID(int=1000 + id_),
        document_title=title,
        document_url=f"https://example.com/{id_}",
        section_path="",
        content=f"chunk-{id_}",
        score=0.0,
    )


def test_rrf_merges_two_rankings() -> None:
    ranking_a = [_make(1), _make(2), _make(3)]
    ranking_b = [_make(2), _make(4), _make(1)]
    merged = reciprocal_rank_fusion([ranking_a, ranking_b], k=60, top_k=5)

    ids = [str(c.chunk_id) for c in merged]
    # Chunk 2 appears at rank 2 and rank 1 — should be the highest.
    # Chunk 1 appears at rank 1 and rank 3 — should be second.
    assert ids[0] == str(uuid.UUID(int=2))
    assert ids[1] == str(uuid.UUID(int=1))


def test_rrf_score_uses_formula() -> None:
    ranking_a = [_make(1)]
    merged = reciprocal_rank_fusion([ranking_a], k=60, top_k=5)
    assert abs(merged[0].score - (1.0 / (60 + 1))) < 1e-9


def test_rrf_respects_top_k() -> None:
    rankings = [[_make(i) for i in range(1, 11)]]
    merged = reciprocal_rank_fusion(rankings, k=60, top_k=3)
    assert len(merged) == 3


def test_rrf_empty_rankings() -> None:
    assert reciprocal_rank_fusion([], k=60, top_k=5) == []
    assert reciprocal_rank_fusion([[], []], k=60, top_k=5) == []


def test_rrf_chunk_seen_only_in_one_ranking_still_included() -> None:
    ranking_a = [_make(1)]
    ranking_b = [_make(2)]
    merged = reciprocal_rank_fusion([ranking_a, ranking_b], k=60, top_k=5)
    ids = {str(c.chunk_id) for c in merged}
    assert ids == {str(uuid.UUID(int=1)), str(uuid.UUID(int=2))}
