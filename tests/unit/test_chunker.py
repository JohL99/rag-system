from pathlib import Path

import pytest

from rag_system.chunker import chunk_markdown_file


@pytest.fixture
def sample_docs():
    return Path("tests/fixtures/sample-docs").resolve()


def test_chunks_by_heading(sample_docs):
    chunks = chunk_markdown_file(sample_docs / "auth.md")
    assert len(chunks) == 2
    assert chunks[0].section == ["## Login"]
    assert chunks[1].section == ["## Logout"]


def test_frontmatter_as_metadata(sample_docs):
    chunks = chunk_markdown_file(sample_docs / "README.md")
    assert chunks[0].metadata.get("title") == "Sample Project"


def test_no_headings_returns_single_chunk(sample_docs):
    chunks = chunk_markdown_file(sample_docs / "no_headings.md")
    assert len(chunks) == 1
    assert chunks[0].section == []
    assert chunks[0].content == "This file has no headings at all."


def test_preamble_before_first_heading_is_captured(sample_docs):
    chunks = chunk_markdown_file(sample_docs / "preamble.md")
    assert len(chunks) == 3
    assert chunks[0].section == []
    assert chunks[0].content == "This is a preamble."
    assert chunks[1].section == ["# Section One"]
    assert chunks[1].content == "Body of section one."
    assert chunks[2].section == ["## Subsection"]
    assert chunks[2].content == "Body of subsection."


def test_empty_content_chunks_are_skipped(sample_docs):
    chunks = chunk_markdown_file(sample_docs / "sparse.md")
    assert [chunk.section for chunk in chunks] == [
        ["# Has Content"],
        ["# Another Heading"],
    ]


def test_empty_body_no_headings_returns_empty_list(sample_docs):
    chunks = chunk_markdown_file(sample_docs / "empty_body.md")
    assert chunks == []


def test_metadata_attached_to_every_chunk(sample_docs):
    chunks = chunk_markdown_file(sample_docs / "preamble.md")
    assert len(chunks) > 1
    assert all(chunk.metadata.get("topic") == "demo" for chunk in chunks)


def test_max_chunk_size_splits_oversized_sections(sample_docs):
    chunks = chunk_markdown_file(sample_docs / "oversized.md", max_chunk_size=30)
    assert len(chunks) > 1
    assert all(chunk.section == ["# Big Section"] for chunk in chunks)
    assert all(len(chunk.content) <= 30 for chunk in chunks)
    expected = " ".join(["word"] * 20)
    assert " ".join(chunk.content for chunk in chunks) == expected


def test_chunk_content_matches_expected_text(sample_docs):
    chunks = chunk_markdown_file(sample_docs / "auth.md")
    assert chunks[0].content == "Use OIDC."
    assert chunks[1].content == "Clear the session."
