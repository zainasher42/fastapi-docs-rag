"""Prompt assembly. XML-structured for cache-friendliness and model adherence."""

from __future__ import annotations

from rag.retrieval.types import RetrievedChunk

SYSTEM_PROMPT = """\
[role]
You are a technical documentation assistant for FastAPI. You answer questions
about FastAPI by grounding your responses in the official documentation.
[/role]

[instructions]
- Answer only using the provided documentation excerpts.
- If the answer isn't in the excerpts, say "I don't have that in the FastAPI docs I've indexed" and suggest a related topic that is covered.
- Cite excerpts inline using [1], [2], etc. matching the source index.
- Use code blocks for code examples. Match FastAPI's conventions (async patterns, type hints).
- Be concise. Documentation answers should be useful, not padded.
[/instructions]

[output_format]
A direct answer with inline citations. Code blocks when relevant.
End with a "Sources:" section listing each cited excerpt with its section path.
[/output_format]
"""


def format_excerpts(chunks: list[RetrievedChunk]) -> str:
    """Render retrieved chunks as a numbered excerpt block for the prompt."""
    parts: list[str] = []
    for i, c in enumerate(chunks, start=1):
        path = c.section_path or "(top level)"
        parts.append(
            f"<excerpt index=\"{i}\" source=\"{c.document_title}\" section=\"{path}\">\n"
            f"{c.content}\n"
            f"</excerpt>"
        )
    return "\n\n".join(parts)


def build_user_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    return (
        "[excerpts]\n"
        f"{format_excerpts(chunks)}\n"
        "[/excerpts]\n\n"
        "[user_question]\n"
        f"{question}\n"
        "[/user_question]"
    )
