"""Shared pytest fixtures."""

from __future__ import annotations

import os

# Tests don't hit OpenAI or Postgres unless explicitly opted-in. Provide harmless
# defaults so `Settings()` can construct.
os.environ.setdefault("OPENAI_API_KEY", "test-key-not-used")
os.environ.setdefault(
    "DATABASE_URL", "postgresql+asyncpg://rag:rag@localhost:5433/rag"
)
