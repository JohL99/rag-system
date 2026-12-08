"""Integration tests for the ChromaDB semantic retriever."""

from pathlib import Path

import pytest

from rag_system.config import ProjectConfig
from rag_system.exceptions import IndexNotFoundError
from rag_system.indexer import Indexer
from rag_system.retriever import Retriever


def _index_fixture_docs(tmp_path, backend):
    """Index the sample-docs fixture into a temporary ChromaDB store."""
    project = Path("tests/fixtures/sample-docs").resolve()
    cfg = ProjectConfig.resolve(
        project_path=str(project),
        docs_dir=".",
        data_dir=str(tmp_path / "rag-data"),
    )
    indexer = Indexer(cfg, backend)
    result = indexer.run()
    assert result.chunks_created > 0
    return cfg


def test_retrieve_after_index(tmp_path, backend):
    cfg = _index_fixture_docs(tmp_path, backend)
    retriever = Retriever(cfg, backend)

    response = retriever.query("authentication")

    assert response.count > 0
    assert response.count == len(response.results)
    assert response.project == str(cfg.project_path)
    assert response.query == "authentication"
    assert any("auth" in snippet.file for snippet in response.results)


def test_retrieve_missing_index(tmp_path, backend):
    project = Path("tests/fixtures/sample-docs").resolve()
    cfg = ProjectConfig.resolve(
        project_path=str(project),
        docs_dir=".",
        data_dir=str(tmp_path / "rag-data"),
    )
    retriever = Retriever(cfg, backend)

    with pytest.raises(IndexNotFoundError):
        retriever.query("authentication")


def test_retrieve_top_k_limits(tmp_path, backend):
    cfg = _index_fixture_docs(tmp_path, backend)
    retriever = Retriever(cfg, backend)

    response = retriever.query("authentication", top_k=3)

    assert 0 < response.count <= 3


def test_retrieve_deserializes_section_and_metadata(tmp_path, backend):
    cfg = _index_fixture_docs(tmp_path, backend)
    retriever = Retriever(cfg, backend)

    response = retriever.query("authentication", top_k=5)

    assert response.results
    for snippet in response.results:
        assert isinstance(snippet.section, list)
        assert isinstance(snippet.metadata, dict)


def test_retrieve_score_in_expected_range(tmp_path, backend):
    cfg = _index_fixture_docs(tmp_path, backend)
    retriever = Retriever(cfg, backend)

    response = retriever.query("authentication", top_k=5)

    assert response.results
    for snippet in response.results:
        assert 0.0 <= snippet.score <= 1.0
