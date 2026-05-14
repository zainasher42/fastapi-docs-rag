"""Tests for prompt construction. Streaming itself is covered indirectly."""

from __future__ import annotations

import uuid

from rag.generation.prompts import (
    SYSTEM_PROMPT,
    build_user_prompt,
    format_excerpts,
)
from rag.retrieval.types import RetrievedChunk


def _chunk(idx: int, content: str, section: str = "Tutorial > Path") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid.UUID(int=idx),
        document_id=uuid.UUID(int=100 + idx),
        document_title="Path Parameters",
        document_url="https://fastapi.tiangolo.com/tutorial/path-params/",
        section_path=section,
        content=content,
        score=0.5,
    )


def test_system_prompt_has_required_sections() -> None:
    for tag in ("[role]", "[instructions]", "[output_format]"):
        assert tag in SYSTEM_PROMPT


def test_excerpts_are_numbered_starting_at_one() -> None:
    chunks = [_chunk(1, "alpha"), _chunk(2, "beta")]
    rendered = format_excerpts(chunks)
    assert 'index="1"' in rendered
    assert 'index="2"' in rendered
    assert "alpha" in rendered
    assert "beta" in rendered


def test_user_prompt_contains_question_and_excerpts() -> None:
    chunks = [_chunk(1, "alpha")]
    prompt = build_user_prompt("How do path params work?", chunks)
    assert "[user_question]" in prompt
    assert "How do path params work?" in prompt
    assert "[excerpts]" in prompt
    assert "alpha" in prompt


def test_excerpts_include_section_path() -> None:
    chunks = [_chunk(1, "alpha", section="Tutorial > Body")]
    rendered = format_excerpts(chunks)
    assert "Tutorial > Body" in rendered


def test_excerpt_with_blank_section_falls_back_to_top_level() -> None:
    chunks = [_chunk(1, "alpha", section="")]
    rendered = format_excerpts(chunks)
    assert "(top level)" in rendered
