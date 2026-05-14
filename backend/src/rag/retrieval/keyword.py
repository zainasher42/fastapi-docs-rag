"""PostgreSQL full-text search using the generated tsvector column."""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from rag.models import Chunk, Document
from rag.retrieval.types import RetrievedChunk


async def keyword_search(
    session: AsyncSession,
    query: str,
    top_k: int,
) -> list[RetrievedChunk]:
    """Return top_k chunks by ts_rank against plainto_tsquery(query)."""
    tsquery = func.plainto_tsquery("english", query)
    rank = func.ts_rank(Chunk.tsvector, tsquery).label("rank")

    stmt = (
        select(
            Chunk.id,
            Chunk.document_id,
            Chunk.section_path,
            Chunk.content,
            Document.title,
            Document.url,
            rank,
        )
        .join(Document, Document.id == Chunk.document_id)
        .where(Chunk.tsvector.op("@@")(tsquery))
        .order_by(rank.desc())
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
            score=float(row.rank),
        )
        for row in rows
    ]
