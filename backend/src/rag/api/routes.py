"""HTTP routes: /api/query (SSE), /api/health, /api/stats."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from openai import AsyncOpenAI
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession
from sse_starlette.sse import EventSourceResponse

from rag.api.schemas import HealthResponse, QueryRequest, StatsResponse
from rag.config import get_settings
from rag.db import get_session
from rag.generation.stream import stream_answer
from rag.models import Chunk, Document

router = APIRouter(prefix="/api")


def get_openai_client() -> AsyncOpenAI:
    return AsyncOpenAI(api_key=get_settings().openai_api_key)


@router.get("/health", response_model=HealthResponse)
async def health(session: AsyncSession = Depends(get_session)) -> HealthResponse:
    db_status = "ok"
    try:
        await session.execute(text("SELECT 1"))
    except Exception:
        db_status = "error"
    return HealthResponse(status="ok", database=db_status)


@router.get("/stats", response_model=StatsResponse)
async def stats(session: AsyncSession = Depends(get_session)) -> StatsResponse:
    doc_count = await session.scalar(select(func.count(Document.id)))
    chunk_count = await session.scalar(select(func.count(Chunk.id)))
    docs = int(doc_count or 0)
    chunks = int(chunk_count or 0)
    avg = round(chunks / docs, 2) if docs else 0.0
    return StatsResponse(documents=docs, chunks=chunks, avg_chunks_per_document=avg)


@router.post("/query")
async def query(
    body: QueryRequest,
    session: AsyncSession = Depends(get_session),
    client: AsyncOpenAI = Depends(get_openai_client),
) -> EventSourceResponse:
    return EventSourceResponse(
        stream_answer(session, client, body.question),
        media_type="text/event-stream",
    )
