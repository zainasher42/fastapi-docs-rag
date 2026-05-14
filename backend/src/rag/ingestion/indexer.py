"""End-to-end ingestion: download docs, chunk, embed, upsert.

Run as: `uv run python -m rag.ingestion.indexer`
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Sequence

from openai import AsyncOpenAI
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from rag.config import get_settings
from rag.db import session_scope
from rag.ingestion.chunker import Chunk as MdChunk
from rag.ingestion.chunker import chunk_document
from rag.ingestion.downloader import SourceDocument, iter_documents
from rag.models import Chunk, Document
from rag.observability.cost import estimate_cost, sum_costs
from rag.observability.logging import get_logger

log = get_logger(__name__)

EMBED_BATCH_SIZE = 100


@retry(
    reraise=True,
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=1, max=20),
    retry=retry_if_exception_type(Exception),
)
async def _embed_batch(client: AsyncOpenAI, model: str, texts: Sequence[str]) -> list[list[float]]:
    resp = await client.embeddings.create(model=model, input=list(texts))
    return [d.embedding for d in resp.data]


async def _upsert_document(
    session: AsyncSession,
    source: SourceDocument,
    md_chunks: list[MdChunk],
    embeddings: list[list[float]],
) -> tuple[bool, int]:
    """Insert or refresh a document and its chunks. Returns (changed, chunk_count)."""
    existing = await session.scalar(select(Document).where(Document.url == source.url))

    if existing and existing.content_hash == source.content_hash:
        return (False, 0)

    if existing:
        await session.execute(delete(Chunk).where(Chunk.document_id == existing.id))
        existing.title = source.title
        existing.content_hash = source.content_hash
        doc_id = existing.id
    else:
        doc = Document(
            id=uuid.uuid4(),
            url=source.url,
            title=source.title,
            content_hash=source.content_hash,
        )
        session.add(doc)
        await session.flush()
        doc_id = doc.id

    for md, emb in zip(md_chunks, embeddings, strict=True):
        session.add(
            Chunk(
                id=uuid.uuid4(),
                document_id=doc_id,
                chunk_index=md.chunk_index,
                content=md.content,
                section_path=md.section_path,
                embedding=emb,
                token_count=md.token_count,
            )
        )

    return (True, len(md_chunks))


async def ingest_all() -> dict[str, int | float]:
    """Run the full ingestion pipeline. Returns summary stats."""
    settings = get_settings()
    client = AsyncOpenAI(api_key=settings.openai_api_key)

    total_docs = 0
    changed_docs = 0
    total_chunks = 0
    total_tokens = 0
    costs = []

    for source in iter_documents():
        total_docs += 1
        md_chunks = chunk_document(title=source.title, markdown=source.content)
        if not md_chunks:
            log.info("ingest_skip_empty", url=source.url)
            continue

        # Quick hash check before paying for embeddings.
        async with session_scope() as session:
            existing = await session.scalar(
                select(Document).where(Document.url == source.url)
            )
            if existing and existing.content_hash == source.content_hash:
                log.info("ingest_unchanged", url=source.url, chunks=len(md_chunks))
                continue

        # Batch-embed all chunks for this document.
        embeddings: list[list[float]] = []
        token_sum = 0
        for i in range(0, len(md_chunks), EMBED_BATCH_SIZE):
            batch = md_chunks[i : i + EMBED_BATCH_SIZE]
            batch_embeds = await _embed_batch(
                client, settings.embedding_model, [c.content for c in batch]
            )
            embeddings.extend(batch_embeds)
            batch_tokens = sum(c.token_count for c in batch)
            token_sum += batch_tokens
            costs.append(
                estimate_cost(settings.embedding_model, input_tokens=batch_tokens)
            )

        async with session_scope() as session:
            changed, count = await _upsert_document(session, source, md_chunks, embeddings)
        if changed:
            changed_docs += 1
            total_chunks += count
            total_tokens += token_sum
            log.info(
                "ingest_doc",
                url=source.url,
                title=source.title,
                chunks=count,
                tokens=token_sum,
            )

    summary = {
        "documents_seen": total_docs,
        "documents_changed": changed_docs,
        "chunks_indexed": total_chunks,
        "tokens_embedded": total_tokens,
        **sum_costs(costs),
    }
    log.info("ingest_complete", **summary)
    return summary


def main() -> None:
    asyncio.run(ingest_all())


if __name__ == "__main__":
    main()
