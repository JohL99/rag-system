"""Unit tests for the retriever module."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from chromadb.errors import NotFoundError

from rag_system.config import ProjectConfig
from rag_system.embeddings import EmbeddingBackend
from rag_system.exceptions import (
    EmbeddingBackendError,
    IndexNotFoundError,
    InvalidTopKError,
    RetrievalError,
)
from rag_system.retriever import Retriever


class FakeBackend(EmbeddingBackend):
    """Deterministic embedding backend for unit tests."""

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


@pytest.fixture
def config(tmp_path: Path) -> ProjectConfig:
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    docs_dir = project_dir / "docs"
    docs_dir.mkdir()
    return ProjectConfig.resolve(
        project_path=str(project_dir),
        data_dir=str(tmp_path / "rag-data"),
    )


def _make_collection(query_results: dict) -> MagicMock:
    collection = MagicMock()
    collection.query.return_value = query_results
    return collection


def _make_client(collection: MagicMock) -> MagicMock:
    client = MagicMock()
    client.get_collection.return_value = collection
    return client


def _default_results(distance: float = 0.1) -> dict:
    return {
        "ids": [["file.md::0"]],
        "documents": [["content"]],
        "distances": [[distance]],
        "metadatas": [
            [
                {
                    "file": "file.md",
                    "section": json.dumps(["# Heading"]),
                    "metadata": json.dumps({"key": "val"}),
                }
            ]
        ],
    }


def test_query_returns_snippets(config: ProjectConfig) -> None:
    backend = FakeBackend()
    collection = _make_collection(_default_results(distance=0.1))
    client = _make_client(collection)

    with patch("rag_system.retriever.chromadb.PersistentClient", return_value=client):
        retriever = Retriever(config, backend)
        response = retriever.query("test", top_k=5)

    assert response.query == "test"
    assert response.project == str(config.project_path)
    assert response.count == len(response.results) == 1
    snippet = response.results[0]
    assert snippet.file == "file.md"
    assert snippet.section == ["# Heading"]
    assert snippet.content == "content"
    assert snippet.metadata == {"key": "val"}
    assert snippet.score == pytest.approx(0.9)


def test_query_missing_collection_raises_index_not_found(config: ProjectConfig) -> None:
    backend = FakeBackend()
    client = MagicMock()
    client.get_collection.side_effect = NotFoundError("Collection not found")

    with patch("rag_system.retriever.chromadb.PersistentClient", return_value=client):
        retriever = Retriever(config, backend)

    with pytest.raises(IndexNotFoundError):
        retriever.query("test")


def test_query_top_k_clamping(config: ProjectConfig) -> None:
    backend = FakeBackend()
    collection = _make_collection(_default_results())

    with patch("rag_system.retriever.chromadb.PersistentClient") as mock_client:
        client = _make_client(collection)
        mock_client.return_value = client
        retriever = Retriever(config, backend)

        retriever.query("test", top_k=0)
        assert collection.query.call_args[1]["n_results"] == 1

        retriever.query("test", top_k=25)
        assert collection.query.call_args[1]["n_results"] == 20


def test_query_invalid_top_k_raises_invalid_top_k(config: ProjectConfig) -> None:
    backend = FakeBackend()
    client = MagicMock()
    client.get_collection.return_value = MagicMock()

    with patch("rag_system.retriever.chromadb.PersistentClient", return_value=client):
        retriever = Retriever(config, backend)

    with pytest.raises(InvalidTopKError):
        retriever.query("test", top_k="not-a-number")


def test_query_embedding_failure_raises_retrieval_error(config: ProjectConfig) -> None:
    backend = MagicMock(spec=EmbeddingBackend)
    backend.embed_query.side_effect = RuntimeError("embed failed")
    client = MagicMock()
    client.get_collection.return_value = MagicMock()

    with patch("rag_system.retriever.chromadb.PersistentClient", return_value=client):
        retriever = Retriever(config, backend)

    with pytest.raises(RetrievalError):
        retriever.query("test")


def test_query_embedding_backend_error_preserved(config: ProjectConfig) -> None:
    backend = MagicMock(spec=EmbeddingBackend)
    backend.embed_query.side_effect = EmbeddingBackendError("model failed")
    client = MagicMock()
    client.get_collection.return_value = MagicMock()

    with patch("rag_system.retriever.chromadb.PersistentClient", return_value=client):
        retriever = Retriever(config, backend)

    with pytest.raises(EmbeddingBackendError):
        retriever.query("test")


def test_query_chromadb_failure_raises_retrieval_error(config: ProjectConfig) -> None:
    backend = FakeBackend()
    collection = MagicMock()
    collection.query.side_effect = RuntimeError("query failed")
    client = _make_client(collection)

    with patch("rag_system.retriever.chromadb.PersistentClient", return_value=client):
        retriever = Retriever(config, backend)

    with pytest.raises(RetrievalError):
        retriever.query("test")


def test_query_corrupt_metadata_raises_retrieval_error(config: ProjectConfig) -> None:
    backend = FakeBackend()
    results = {
        "ids": [["file.md::0"]],
        "documents": [["content"]],
        "distances": [[0.1]],
        "metadatas": [[{"file": "file.md", "section": "not-json", "metadata": "{}"}]],
    }
    collection = _make_collection(results)
    client = _make_client(collection)

    with patch("rag_system.retriever.chromadb.PersistentClient", return_value=client):
        retriever = Retriever(config, backend)

    with pytest.raises(RetrievalError):
        retriever.query("test")


def test_query_negative_distance_score_clamped(config: ProjectConfig) -> None:
    backend = FakeBackend()
    results = {
        "ids": [["file.md::0"]],
        "documents": [["content"]],
        "distances": [[1.5]],
        "metadatas": [[{"file": "file.md", "section": "[]", "metadata": "{}"}]],
    }
    collection = _make_collection(results)
    client = _make_client(collection)

    with patch("rag_system.retriever.chromadb.PersistentClient", return_value=client):
        retriever = Retriever(config, backend)
        response = retriever.query("test")

    assert response.results[0].score == 0.0


def test_query_none_metadata_values_use_defaults(config: ProjectConfig) -> None:
    backend = FakeBackend()
    results = {
        "ids": [["file.md::0"]],
        "documents": [["content"]],
        "distances": [[0.1]],
        "metadatas": [[{"file": "file.md", "section": None, "metadata": None}]],
    }
    collection = _make_collection(results)
    client = _make_client(collection)

    with patch("rag_system.retriever.chromadb.PersistentClient", return_value=client):
        retriever = Retriever(config, backend)
        response = retriever.query("test")

    snippet = response.results[0]
    assert snippet.section == []
    assert snippet.metadata == {}
