"""Integration tests for the FastAPI HTTP server."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rag_system.router import RagRouter
from rag_system.server import app


@pytest.fixture
def sample_project() -> Path:
    return Path("tests/fixtures/sample-docs").resolve()


@pytest.fixture
def empty_project(tmp_path: Path) -> Path:
    project = tmp_path / "empty-project"
    project.mkdir()
    return project


@pytest.fixture(autouse=True)
def patch_server_router(monkeypatch, backend):
    """Reuse the session embedding backend so each request does not reload the model."""
    monkeypatch.setattr("rag_system.server.router", RagRouter(embedding_backend=backend))


@pytest.fixture(autouse=True)
def set_rag_data_dir(monkeypatch, tmp_path: Path):
    """Point the server data directory at a per-test temp path."""
    monkeypatch.setenv("RAG_DATA_DIR", str(tmp_path))


@pytest.fixture
def client():
    return TestClient(app)


def test_query_missing_docs_dir_returns_error(client: TestClient, empty_project: Path) -> None:
    response = client.post(
        "/query", json={"query": "authentication", "project_path": str(empty_project)}
    )

    assert response.status_code == 400
    body = response.json()
    assert body["success"] is False
    assert body["error"]["type"] == "docs_dir_not_found"


def test_index_fixture_project_returns_chunks(client: TestClient, sample_project: Path) -> None:
    response = client.post("/index", json={"project_path": str(sample_project), "docs_dir": "."})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["chunks_created"] > 0
    assert body["files_indexed"] > 0


def test_status_before_indexing_returns_not_indexed(
    client: TestClient, sample_project: Path
) -> None:
    response = client.get("/status", params={"project_path": str(sample_project)})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["indexed"] is False
    assert body["chunk_count"] == 0
    assert body["file_count"] == 0


def test_status_after_indexing_returns_indexed(client: TestClient, sample_project: Path) -> None:
    client.post("/index", json={"project_path": str(sample_project), "docs_dir": "."})

    response = client.get("/status", params={"project_path": str(sample_project)})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["indexed"] is True
    assert body["chunk_count"] > 0
    assert body["file_count"] > 0


def test_query_after_indexing_returns_results(client: TestClient, sample_project: Path) -> None:
    client.post("/index", json={"project_path": str(sample_project), "docs_dir": "."})

    response = client.post(
        "/query",
        json={"query": "authentication", "project_path": str(sample_project), "docs_dir": "."},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["query"] == "authentication"
    assert body["count"] > 0
    assert len(body["results"]) > 0


def test_purge_deletes_index_after_indexing(client: TestClient, sample_project: Path) -> None:
    client.post("/index", json={"project_path": str(sample_project), "docs_dir": "."})

    response = client.post("/purge", params={"project_path": str(sample_project)})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is True
    assert body["purged"] is True

    status_response = client.get("/status", params={"project_path": str(sample_project)})
    assert status_response.status_code == 200, status_response.text
    status_body = status_response.json()
    assert status_body["indexed"] is False
