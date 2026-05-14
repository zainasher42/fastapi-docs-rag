"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API keys
    openai_api_key: str = Field(..., description="OpenAI API key.")

    # Database
    database_url: str = Field(
        default="postgresql+asyncpg://rag:rag@localhost:5433/rag",
        description="Async SQLAlchemy DSN. Must use asyncpg driver.",
    )

    # OpenAI models
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536
    generation_model: str = "gpt-4o-mini"

    # Retrieval
    retrieval_top_k: int = 10
    retrieval_candidates_per_method: int = 20
    rrf_k: int = 60

    # Chunking
    chunk_max_tokens: int = 600
    chunk_min_tokens: int = 150

    # Ingestion
    fastapi_repo_url: str = "https://github.com/fastapi/fastapi.git"
    fastapi_repo_cache: Path = Path(".cache/fastapi")
    fastapi_docs_subpath: str = "docs/en/docs"
    fastapi_docs_base_url: str = "https://fastapi.tiangolo.com"

    # API
    cors_allow_origins: str = "http://localhost:3000"

    # Observability
    log_level: str = "INFO"

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.cors_allow_origins.split(",") if o.strip()]


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()  # type: ignore[call-arg]
    return _settings
