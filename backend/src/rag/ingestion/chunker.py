"""Structure-aware markdown chunker.

Splits markdown at H2/H3 boundaries by default. If a section is too large
(> chunk_max_tokens), splits further at paragraph boundaries. If a section is
too small (< chunk_min_tokens), merges with the next sibling under the same
parent. Each chunk gets a context header (title + section path) so retrieved
chunks stand alone.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import tiktoken

from rag.config import get_settings

_ENCODER = tiktoken.get_encoding("cl100k_base")

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", flags=re.MULTILINE)
_FENCE_RE = re.compile(r"^```")


def count_tokens(text: str) -> int:
    return len(_ENCODER.encode(text))


@dataclass
class Section:
    """A logical section of a markdown document, bounded by headings."""

    level: int  # 1 for H1, 2 for H2, ... 0 for preamble before any heading
    heading: str  # heading text, empty for preamble
    path: list[str]  # ancestor headings ending with this one (excluding preamble)
    body: str  # raw markdown content under this heading (no children appended)

    @property
    def section_path(self) -> str:
        return " > ".join(self.path) if self.path else ""


@dataclass
class Chunk:
    """A retrievable chunk ready for embedding."""

    content: str  # includes the context header
    section_path: str
    chunk_index: int = 0
    token_count: int = field(default=0)


def _split_sections(markdown: str) -> list[Section]:
    """Split a markdown document into flat sections by heading, code-fence aware."""
    lines = markdown.splitlines()
    in_fence = False
    breaks: list[tuple[int, int, str]] = []  # (line_idx, level, heading)
    for i, line in enumerate(lines):
        if _FENCE_RE.match(line.strip()):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = _HEADING_RE.match(line)
        if m:
            breaks.append((i, len(m.group(1)), m.group(2).strip()))

    sections: list[Section] = []
    ancestors: list[tuple[int, str]] = []  # (level, heading)

    # Preamble (before any heading)
    first_break = breaks[0][0] if breaks else len(lines)
    preamble = "\n".join(lines[:first_break]).strip()
    if preamble:
        sections.append(Section(level=0, heading="", path=[], body=preamble))

    for idx, (line_idx, level, heading) in enumerate(breaks):
        end = breaks[idx + 1][0] if idx + 1 < len(breaks) else len(lines)
        # Body excludes the heading line itself.
        body = "\n".join(lines[line_idx + 1 : end]).strip()

        while ancestors and ancestors[-1][0] >= level:
            ancestors.pop()
        ancestors.append((level, heading))
        path = [h for _, h in ancestors]

        sections.append(Section(level=level, heading=heading, path=path, body=body))

    return sections


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'`])")


def _split_long_block(block: str, max_tokens: int) -> list[str]:
    """Split a block (paragraph or code fence) that exceeds max_tokens.

    Code fences are kept intact (splitting mid-fence would break syntax). Prose
    is split by sentence; if a single sentence still exceeds the budget, falls
    back to a token-bounded slice via tiktoken.
    """
    if block.lstrip().startswith("```"):
        return [block]

    sentences = _SENTENCE_SPLIT_RE.split(block) if block else []
    if len(sentences) <= 1:
        # No sentence boundaries — slice by token.
        tokens = _ENCODER.encode(block)
        slices: list[str] = []
        for i in range(0, len(tokens), max_tokens):
            slices.append(_ENCODER.decode(tokens[i : i + max_tokens]))
        return slices

    groups: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for sent in sentences:
        st = count_tokens(sent)
        if st > max_tokens:
            if current:
                groups.append(" ".join(current))
                current = []
                current_tokens = 0
            groups.extend(_split_long_block(sent, max_tokens))
            continue
        if current_tokens + st > max_tokens and current:
            groups.append(" ".join(current))
            current = [sent]
            current_tokens = st
        else:
            current.append(sent)
            current_tokens += st
    if current:
        groups.append(" ".join(current))
    return groups


def _split_by_paragraphs(text: str, max_tokens: int) -> list[str]:
    """Split body into paragraph groups, each under max_tokens, respecting code fences."""
    if not text.strip():
        return []
    # Treat consecutive blank lines as paragraph separators, but keep code fences whole.
    blocks: list[str] = []
    buf: list[str] = []
    in_fence = False
    for line in text.splitlines():
        stripped = line.strip()
        if _FENCE_RE.match(stripped):
            in_fence = not in_fence
            buf.append(line)
            continue
        if not stripped and not in_fence:
            if buf:
                blocks.append("\n".join(buf).strip())
                buf = []
            continue
        buf.append(line)
    if buf:
        blocks.append("\n".join(buf).strip())

    # Pre-split any block that on its own exceeds the budget.
    expanded: list[str] = []
    for block in blocks:
        if count_tokens(block) > max_tokens:
            expanded.extend(_split_long_block(block, max_tokens))
        else:
            expanded.append(block)

    groups: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for block in expanded:
        bt = count_tokens(block)
        if current_tokens + bt > max_tokens and current:
            groups.append("\n\n".join(current))
            current = [block]
            current_tokens = bt
        else:
            current.append(block)
            current_tokens += bt
    if current:
        groups.append("\n\n".join(current))
    return groups


def _build_header(title: str, section_path: str) -> str:
    if section_path:
        return f"[Source: {title}]\n[Section: {section_path}]\n\n"
    return f"[Source: {title}]\n\n"


def chunk_document(
    title: str,
    markdown: str,
    max_tokens: int | None = None,
    min_tokens: int | None = None,
) -> list[Chunk]:
    """Convert a markdown document into a list of retrievable chunks.

    Algorithm:
      1. Split into sections by heading (code-fence aware).
      2. Drop sections with empty bodies (heading-only / parent containers).
      3. For each section: if body > max_tokens, paragraph-split. Otherwise keep whole.
      4. Merge any chunk under min_tokens with the next chunk that shares the
         same parent path, to avoid stranded one-liners.
      5. Prepend the context header to each chunk's content.
    """
    settings = get_settings()
    max_t = max_tokens or settings.chunk_max_tokens
    min_t = min_tokens or settings.chunk_min_tokens

    sections = _split_sections(markdown)

    # Stage 1: explode each section into pre-merge pieces.
    pieces: list[tuple[str, str]] = []  # (section_path, body)
    for sec in sections:
        if not sec.body.strip():
            continue
        if count_tokens(sec.body) <= max_t:
            pieces.append((sec.section_path, sec.body))
        else:
            for piece in _split_by_paragraphs(sec.body, max_t):
                pieces.append((sec.section_path, piece))

    # Stage 2: merge undersize pieces into the next piece under the same parent.
    merged: list[tuple[str, str]] = []
    i = 0
    while i < len(pieces):
        path, body = pieces[i]
        tokens = count_tokens(body)
        if (
            tokens < min_t
            and i + 1 < len(pieces)
            and _share_parent(path, pieces[i + 1][0])
            and count_tokens(body + "\n\n" + pieces[i + 1][1]) <= max_t
        ):
            next_path, next_body = pieces[i + 1]
            combined_path = _common_parent_path(path, next_path) or next_path
            merged.append((combined_path, body + "\n\n" + next_body))
            i += 2
        else:
            merged.append((path, body))
            i += 1

    # Stage 3: prepend header and finalize.
    chunks: list[Chunk] = []
    for idx, (path, body) in enumerate(merged):
        header = _build_header(title, path)
        content = header + body.strip()
        chunks.append(
            Chunk(
                content=content,
                section_path=path,
                chunk_index=idx,
                token_count=count_tokens(content),
            )
        )
    return chunks


def _share_parent(a: str, b: str) -> bool:
    """Whether two section paths share at least one common ancestor heading."""
    if not a or not b:
        return False
    a_parts = a.split(" > ")
    b_parts = b.split(" > ")
    return a_parts[0] == b_parts[0]


def _common_parent_path(a: str, b: str) -> str:
    a_parts = a.split(" > ") if a else []
    b_parts = b.split(" > ") if b else []
    common: list[str] = []
    for x, y in zip(a_parts, b_parts, strict=False):
        if x == y:
            common.append(x)
        else:
            break
    return " > ".join(common)
