"""Vector similarity search via pgvector cosine distance."""

from __future__ import annotations

from openai import AsyncOpenAI
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from rag.config import get_settings
from rag.models import Chunk, Document
from rag.retrieval.types import RetrievedChunk


async def embed_query(client: AsyncOpenAI, query: str) -> list[float]:
    settings = get_settings()
    resp = await client.embeddings.create(model=settings.embedding_model, input=query)
    return resp.data[0].embedding


async def vector_search(
    session: AsyncSession,
    query_embedding: list[float],
    top_k: int,
) -> list[RetrievedChunk]:
    """Return top_k chunks by cosine similarity (higher = closer)."""
    distance = Chunk.embedding.cosine_distance(query_embedding)
    stmt = (
        select(
            Chunk.id,
            Chunk.document_id,
            Chunk.section_path,
            Chunk.content,
            Document.title,
            Document.url,
            distance.label("distance"),
        )
        .join(Document, Document.id == Chunk.document_id)
        .order_by(distance.asc())
        .limit(top_k)
    )
    rows = (await session.execute(stmt)).all()
    return [
        RetrievedChunk(
            chunk_id=row.id,
            document_id=row.document_id,
            document_title=row.title,
            document_url=row.url,
            section_path=row.section_path,
            content=row.content,
            score=1.0 - float(row.distance),
        )
        for row in rows
    ]
