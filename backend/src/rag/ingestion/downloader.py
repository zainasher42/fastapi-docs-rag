"""Clone (or pull) the FastAPI repo and yield markdown documents from docs/en/docs."""

from __future__ import annotations

import hashlib
import re
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import frontmatter

from rag.config import get_settings
from rag.observability.logging import get_logger

log = get_logger(__name__)

# Auto-generated reference pages are noisy and would dominate retrieval.
SKIP_PATH_FRAGMENTS: tuple[str, ...] = (
    "reference/",
    "release-notes",
    "fastapi-people",
)


@dataclass(frozen=True)
class SourceDocument:
    """A markdown document sourced from the FastAPI repo."""

    relative_path: str  # e.g. "tutorial/path-params.md"
    title: str
    url: str  # canonical fastapi.tiangolo.com URL
    content: str  # markdown body (frontmatter stripped)
    content_hash: str


def ensure_repo(cache_dir: Path, repo_url: str) -> Path:
    """Clone the repo if missing, otherwise fast-forward. Returns the repo path."""
    cache_dir = cache_dir.resolve()
    cache_dir.parent.mkdir(parents=True, exist_ok=True)

    if (cache_dir / ".git").exists():
        log.info("repo_pull", path=str(cache_dir))
        subprocess.run(
            ["git", "-C", str(cache_dir), "pull", "--ff-only", "--quiet"],
            check=True,
        )
    else:
        log.info("repo_clone", url=repo_url, path=str(cache_dir))
        subprocess.run(
            ["git", "clone", "--depth", "1", "--quiet", repo_url, str(cache_dir)],
            check=True,
        )
    return cache_dir


def _should_skip(rel_path: str) -> bool:
    return any(frag in rel_path for frag in SKIP_PATH_FRAGMENTS)


def _derive_url(rel_path: str, base_url: str) -> str:
    # docs/en/docs/tutorial/path-params.md -> {base_url}/tutorial/path-params/
    slug = rel_path.removesuffix(".md")
    if slug.endswith("/index"):
        slug = slug.removesuffix("/index")
    return f"{base_url.rstrip('/')}/{slug}/" if slug else f"{base_url.rstrip('/')}/"


def _derive_title(content: str, fallback: str) -> str:
    # First H1 heading wins.
    m = re.search(r"^#\s+(.+?)\s*$", content, flags=re.MULTILINE)
    if m:
        return m.group(1).strip()
    return fallback


def iter_documents() -> Iterator[SourceDocument]:
    """Yield every English markdown doc under docs/en/docs, skipping noisy paths."""
    settings = get_settings()
    repo_root = ensure_repo(settings.fastapi_repo_cache, settings.fastapi_repo_url)
    docs_root = repo_root / settings.fastapi_docs_subpath

    if not docs_root.exists():
        raise FileNotFoundError(
            f"Docs directory not found at {docs_root}. "
            f"Has the FastAPI repo layout changed?"
        )

    for md_path in sorted(docs_root.rglob("*.md")):
        rel = md_path.relative_to(docs_root).as_posix()
        if _should_skip(rel):
            continue

        raw = md_path.read_text(encoding="utf-8")
        post = frontmatter.loads(raw)
        body = post.content.strip()
        if not body:
            continue

        fallback_title = rel.removesuffix(".md").replace("/", " · ")
        title = _derive_title(body, fallback_title)
        url = _derive_url(rel, settings.fastapi_docs_base_url)
        content_hash = hashlib.sha256(body.encode("utf-8")).hexdigest()

        yield SourceDocument(
            relative_path=rel,
            title=title,
            url=url,
            content=body,
            content_hash=content_hash,
        )
