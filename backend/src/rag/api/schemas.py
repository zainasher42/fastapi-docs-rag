"""Pydantic schemas for request and response payloads."""

from __future__ import annotations

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    conversation_id: str | None = None


class HealthResponse(BaseModel):
    status: str
    database: str


class StatsResponse(BaseModel):
    documents: int
    chunks: int
    avg_chunks_per_document: float
