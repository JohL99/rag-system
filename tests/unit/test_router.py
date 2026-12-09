"""Unit tests for the shared RagRouter."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from chromadb.errors import NotFoundError

from rag_system.config import ProjectConfig
from rag_system.embeddings import EmbeddingBackend
from rag_system.exceptions import (
    DocsDirNotFoundError,
    IndexFailedError,
    PurgeError,
    RetrievalError,
)
from rag_system.models import IndexRequest, IndexStatus, PurgeResult, QueryRequest
from rag_system.router import RagRouter


class FakeBackend(EmbeddingBackend):
    """Deterministic lightweight backend for unit tests."""

    def __init__(self, dim: int = 384):
        self.dim = dim

    def embed_query(self, text: str) -> list[float]:
        return [1.0] * self.dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(i)] * self.dim for i in range(len(texts))]


@pytest.fixture
def sample_project(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    docs = project / "docs"
    docs.mkdir(parents=True)
    (docs / "auth.md").write_text("# Auth\n\nUse OIDC.\n")
    (project / "README.md").write_text("# Project\n\nOverview.\n")
    return project


def _resolved_config(project: Path, data_dir: Path, **kwargs) -> ProjectConfig:
    return ProjectConfig.resolve(
        project_path=str(project),
        data_dir=str(data_dir),
        **kwargs,
    )


def test_query_delegates_to_retriever(sample_project: Path, tmp_path: Path) -> None:
    cfg = _resolved_config(sample_project, tmp_path / "rag-data")
    router = RagRouter(embedding_backend=FakeBackend())

    query_request = QueryRequest(
        project_path=str(sample_project),
        query="authentication",
        top_k=3,
    )

    expected_response = MagicMock()
    expected_response.query = query_request.query
    expected_response.project = str(cfg.project_path)
    expected_response.count = 1

    retriever = MagicMock()
    retriever.query.return_value = expected_response
    with (
        patch.object(router, "_config", return_value=cfg),
        patch("rag_system.router.Retriever", return_value=retriever),
    ):
        response = router.query(query_request, data_dir=str(tmp_path / "rag-data"))

    assert response is expected_response
    retriever.query.assert_called_once_with("authentication", top_k=3)


def test_index_delegates_to_indexer(sample_project: Path, tmp_path: Path) -> None:
    cfg = _resolved_config(sample_project, tmp_path / "rag-data")
    router = RagRouter(embedding_backend=FakeBackend())

    index_request = IndexRequest(project_path=str(sample_project))

    expected_result = MagicMock()
    expected_result.project = str(cfg.project_path)
    expected_result.files_indexed = 2

    indexer = MagicMock()
    indexer.run.return_value = expected_result
    with (
        patch.object(router, "_config", return_value=cfg),
        patch("rag_system.router.Indexer", return_value=indexer),
    ):
        result = router.index(index_request, data_dir=str(tmp_path / "rag-data"))

    assert result is expected_result
    indexer.run.assert_called_once_with()


def test_status_returns_indexed_true_when_collection_exists(
    sample_project: Path, tmp_path: Path
) -> None:
    router = RagRouter(embedding_backend=FakeBackend())
    data_dir = tmp_path / "rag-data"
    cfg = _resolved_config(sample_project, data_dir)
    cfg.ensure_data_dir()
    cfg.hashes_path.write_text(json.dumps({"a": "1", "b": "2"}))

    collection = MagicMock()
    collection.count.return_value = 7
    client = MagicMock()
    client.get_collection.return_value = collection

    with (
        patch.object(router, "_config", return_value=cfg),
        patch("rag_system.router.chromadb.PersistentClient", return_value=client),
    ):
        status = router.status(str(sample_project), data_dir=str(data_dir))

    assert isinstance(status, IndexStatus)
    assert status.project == str(cfg.project_path)
    assert status.indexed is True
    assert status.file_count == 2
    assert status.chunk_count == 7
    client.get_collection.assert_called_once_with("docs")


def test_status_returns_indexed_false_when_collection_missing(
    sample_project: Path, tmp_path: Path
) -> None:
    router = RagRouter(embedding_backend=FakeBackend())
    data_dir = tmp_path / "rag-data"
    cfg = _resolved_config(sample_project, data_dir)
    cfg.ensure_data_dir()

    client = MagicMock()
    client.get_collection.side_effect = NotFoundError("Collection docs does not exist")

    mock_config = MagicMock(return_value=cfg)
    with (
        patch.object(router, "_config", mock_config),
        patch("rag_system.router.chromadb.PersistentClient", return_value=client),
    ):
        status = router.status(str(sample_project), data_dir=str(data_dir))

    assert isinstance(status, IndexStatus)
    assert status.project == str(cfg.project_path)
    assert status.indexed is False
    assert status.file_count == 0
    assert status.chunk_count == 0
    client.get_collection.assert_called_once_with("docs")


def test_status_file_count_falls_back_to_zero_for_unreadable_hashes(
    sample_project: Path, tmp_path: Path
) -> None:
    router = RagRouter(embedding_backend=FakeBackend())
    data_dir = tmp_path / "rag-data"
    cfg = _resolved_config(sample_project, data_dir)
    cfg.ensure_data_dir()
    cfg.hashes_path.write_text("not-json")

    collection = MagicMock()
    collection.count.return_value = 5
    client = MagicMock()
    client.get_collection.return_value = collection

    with (
        patch.object(router, "_config", return_value=cfg),
        patch("rag_system.router.chromadb.PersistentClient", return_value=client),
    ):
        status = router.status(str(sample_project), data_dir=str(data_dir))

    assert isinstance(status, IndexStatus)
    assert status.indexed is True
    assert status.file_count == 0
    assert status.chunk_count == 5
    client.get_collection.assert_called_once_with("docs")


def test_status_returns_indexed_false_when_no_chroma_dir(
    sample_project: Path, tmp_path: Path
) -> None:
    router = RagRouter(embedding_backend=FakeBackend())
    data_dir = tmp_path / "rag-data"
    cfg = _resolved_config(sample_project, data_dir)

    with (
        patch.object(router, "_config", return_value=cfg),
        patch("rag_system.router.chromadb.PersistentClient") as mock_client,
    ):
        status = router.status(str(sample_project), data_dir=str(data_dir))

    assert isinstance(status, IndexStatus)
    assert status.indexed is False
    assert status.file_count == 0
    mock_client.assert_not_called()


def test_purge_deletes_project_data_dir(sample_project: Path, tmp_path: Path) -> None:
    router = RagRouter(embedding_backend=FakeBackend())
    data_dir = tmp_path / "rag-data"
    cfg = _resolved_config(sample_project, data_dir)
    cfg.ensure_data_dir()
    marker = cfg.project_data_dir / "marker.txt"
    marker.write_text("data")

    assert cfg.project_data_dir.exists()

    result = router.purge(str(sample_project), data_dir=str(data_dir))

    assert result == PurgeResult(success=True, project=str(cfg.project_path), purged=True)
    assert not cfg.project_data_dir.exists()


def test_purge_wraps_unexpected_removal_error(sample_project: Path, tmp_path: Path) -> None:
    router = RagRouter(embedding_backend=FakeBackend())
    data_dir = tmp_path / "rag-data"
    cfg = _resolved_config(sample_project, data_dir)
    cfg.ensure_data_dir()

    with (
        patch.object(router, "_config", return_value=cfg),
        patch("rag_system.router.shutil.rmtree") as mock_rmtree,
    ):
        mock_rmtree.side_effect = OSError("permission denied")
        with pytest.raises(PurgeError):
            router.purge(str(sample_project), data_dir=str(data_dir))


def test_typed_errors_propagate(sample_project: Path, tmp_path: Path) -> None:
    router = RagRouter(embedding_backend=FakeBackend())
    bad_docs_request = IndexRequest(
        project_path=str(tmp_path / "empty-project"),
        docs_dir="missing-docs",
    )
    (tmp_path / "empty-project").mkdir()

    with pytest.raises(DocsDirNotFoundError):
        router.index(bad_docs_request, data_dir=str(tmp_path / "rag-data"))


def test_query_wraps_unexpected_retriever_error(sample_project: Path, tmp_path: Path) -> None:
    router = RagRouter(embedding_backend=FakeBackend())
    request = QueryRequest(
        project_path=str(sample_project),
        query="auth",
    )

    mock_config = MagicMock()
    cfg = _resolved_config(sample_project, tmp_path / "rag-data")
    mock_config.return_value = cfg
    with (
        patch.object(router, "_config", mock_config),
        patch("rag_system.router.Retriever") as mock_retriever_cls,
    ):
        mock_retriever_cls.side_effect = RuntimeError("boom")
        with pytest.raises(RetrievalError):
            router.query(request, data_dir=str(tmp_path / "rag-data"))


def test_index_wraps_unexpected_indexer_error(sample_project: Path, tmp_path: Path) -> None:
    router = RagRouter(embedding_backend=FakeBackend())
    request = IndexRequest(project_path=str(sample_project))

    mock_config = MagicMock()
    cfg = _resolved_config(sample_project, tmp_path / "rag-data")
    mock_config.return_value = cfg
    with (
        patch.object(router, "_config", mock_config),
        patch("rag_system.router.Indexer") as mock_indexer_cls,
    ):
        mock_indexer_cls.side_effect = RuntimeError("boom")
        with pytest.raises(IndexFailedError):
            router.index(request, data_dir=str(tmp_path / "rag-data"))


def test_status_wraps_unexpected_chromadb_error(sample_project: Path, tmp_path: Path) -> None:
    router = RagRouter(embedding_backend=FakeBackend())
    data_dir = tmp_path / "rag-data"
    cfg = _resolved_config(sample_project, data_dir)
    cfg.ensure_data_dir()

    client = MagicMock()
    client.get_collection.side_effect = RuntimeError("disk failure")

    with (
        patch.object(router, "_config", return_value=cfg),
        patch("rag_system.router.chromadb.PersistentClient", return_value=client),
        pytest.raises(IndexFailedError),
    ):
        router.status(str(sample_project), data_dir=str(data_dir))


def test_default_backend_is_sentence_transformer_backend() -> None:
    with patch("rag_system.router.SentenceTransformerBackend") as mock_backend_cls:
        mock_backend_cls.return_value = MagicMock(spec=EmbeddingBackend)
        router = RagRouter()
        assert router.embedding_backend is mock_backend_cls.return_value
        mock_backend_cls.assert_called_once_with()


def test_config_resolution_uses_request_fields(sample_project: Path, tmp_path: Path) -> None:
    router = RagRouter(embedding_backend=FakeBackend())
    data_dir = tmp_path / "rag-data"
    request = IndexRequest(
        project_path=str(sample_project),
        docs_dir="docs",
        include="**/*.md",
        exclude="draft-*",
        max_chunk_size=512,
    )

    result = router.index(request, data_dir=str(data_dir))

    assert result.project == str(sample_project.resolve())
    assert result.chunks_created > 0
