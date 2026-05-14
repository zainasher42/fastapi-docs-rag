"""Shared retrieval data types."""

from __future__ import annotations

import uuid
from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk returned by a retriever, with its score and source metadata."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_title: str
    document_url: str
    section_path: str
    content: str
    score: float

    def to_dict(self) -> dict[str, object]:
        return {
            "chunk_id": str(self.chunk_id),
            "document_id": str(self.document_id),
            "document_title": self.document_title,
            "document_url": self.document_url,
            "section_path": self.section_path,
            "content": self.content,
            "score": self.score,
        }
