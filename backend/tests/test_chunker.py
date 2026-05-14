"""Tests for the structure-aware chunker."""

from __future__ import annotations

import textwrap

from rag.ingestion.chunker import chunk_document, count_tokens


def test_header_prepended_to_every_chunk() -> None:
    md = textwrap.dedent(
        """
        # Tutorial

        Intro paragraph.

        ## Path Parameters

        Path parameters look like this.

        ## Query Parameters

        Query parameters look like this.
        """
    ).strip()

    chunks = chunk_document(title="Tutorial", markdown=md)

    assert len(chunks) >= 2
    for c in chunks:
        assert c.content.startswith("[Source: Tutorial]")


def test_section_path_reflects_hierarchy() -> None:
    md = textwrap.dedent(
        """
        # Body

        ## Multiple Parameters

        You can declare multiple body parameters.
        """
    ).strip()

    chunks = chunk_document(title="Body", markdown=md)
    matching = [c for c in chunks if "multiple body parameters" in c.content.lower()]
    assert matching, "Expected a chunk containing the body paragraph"
    assert matching[0].section_path == "Body > Multiple Parameters"
    assert "[Section: Body > Multiple Parameters]" in matching[0].content


def test_large_section_is_split_at_paragraphs() -> None:
    paragraph = ("Lorem ipsum dolor sit amet. " * 60).strip()
    md = f"# Big\n\n## Section\n\n{paragraph}\n\n{paragraph}\n\n{paragraph}\n"

    chunks = chunk_document(
        title="Big", markdown=md, max_tokens=150, min_tokens=20
    )

    assert len(chunks) >= 2
    for c in chunks:
        # Header tokens add some overhead, allow a generous margin.
        assert c.token_count <= 250


def test_small_section_is_merged_with_sibling() -> None:
    md = textwrap.dedent(
        """
        # Parent

        ## A

        Short.

        ## B

        Also short.
        """
    ).strip()

    chunks = chunk_document(title="Parent", markdown=md, max_tokens=600, min_tokens=100)

    # Both leaves are tiny and share the same parent, so they should merge.
    bodies = [c.content for c in chunks]
    assert any("Short." in b and "Also short." in b for b in bodies)


def test_code_fence_with_heading_inside_is_not_split() -> None:
    md = textwrap.dedent(
        """
        # Code Example

        Here is some code:

        ```python
        # This is a comment that looks like a heading
        def main():
            pass
        ```

        After the code.
        """
    ).strip()

    chunks = chunk_document(title="Code Example", markdown=md)

    # The `# This is a comment...` inside the fence must not create a section break.
    code_chunks = [c for c in chunks if "def main()" in c.content]
    assert code_chunks
    assert "def main():" in code_chunks[0].content


def test_chunk_indices_are_sequential() -> None:
    md = "# T\n\n## A\n\nalpha\n\n## B\n\nbeta\n\n## C\n\ngamma\n"
    chunks = chunk_document(title="T", markdown=md, max_tokens=600, min_tokens=1)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_token_count_is_populated() -> None:
    md = "# T\n\n## A\n\nHello world.\n"
    chunks = chunk_document(title="T", markdown=md)
    assert all(c.token_count > 0 for c in chunks)
    assert all(c.token_count == count_tokens(c.content) for c in chunks)
