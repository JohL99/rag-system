"""Shared integration-test fixtures and helpers."""

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from rag_system.embeddings import SentenceTransformerBackend
from rag_system.router import RagRouter


@pytest.fixture(scope="session")
def backend():
    """Load the embedding model once per test session."""
    return SentenceTransformerBackend()


@pytest.fixture
def runner():
    """Provide a fresh Click CLI runner per test."""
    return CliRunner()


@pytest.fixture
def sample_project() -> Path:
    """Return the path to the sample-docs fixture project."""
    return Path("tests/fixtures/sample-docs").resolve()


@pytest.fixture(autouse=True)
def patch_router_backend(monkeypatch, backend):
    """Reuse the session embedding backend so CLI invocations do not reload the model."""

    def _get_router():
        return RagRouter(embedding_backend=backend)

    monkeypatch.setattr("rag_system.cli._get_router", _get_router)


@pytest.fixture(autouse=True)
def set_rag_data_dir(monkeypatch, tmp_path: Path):
    """Point the CLI data directory at a per-test temp path."""
    monkeypatch.setenv("RAG_DATA_DIR", str(tmp_path / "rag-data"))


def json_output(result) -> dict:
    """Parse the JSON emitted by a successful CLI invocation."""
    return json.loads(result.output)
