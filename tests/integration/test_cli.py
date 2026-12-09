"""Integration tests for the Click CLI."""

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from rag_system.cli import cli
from rag_system.router import RagRouter


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def sample_project() -> Path:
    return Path("tests/fixtures/sample-docs").resolve()


@pytest.fixture
def empty_project(tmp_path: Path) -> Path:
    project = tmp_path / "empty-project"
    project.mkdir()
    return project


@pytest.fixture(autouse=True)
def patch_router_backend(monkeypatch, backend):
    """Reuse the session embedding backend so each CLI invocation does not reload the model."""

    def _get_router():
        return RagRouter(embedding_backend=backend)

    monkeypatch.setattr("rag_system.cli._get_router", _get_router)


@pytest.fixture(autouse=True)
def set_rag_data_dir(monkeypatch, tmp_path: Path):
    """Point the CLI data directory at a per-test temp path."""
    monkeypatch.setenv("RAG_DATA_DIR", str(tmp_path))


def _json_output(result):
    return json.loads(result.output)


def test_query_missing_docs_dir_returns_error(runner: CliRunner, empty_project: Path) -> None:
    result = runner.invoke(cli, ["query", "test", "--project", str(empty_project)])

    assert result.exit_code == 1
    assert "docs_dir_not_found" in result.output.lower()


def test_index_fixture_project_returns_chunks(runner: CliRunner, sample_project: Path) -> None:
    result = runner.invoke(
        cli,
        ["index", "--project", str(sample_project), "--docs-dir", "."],
    )

    assert result.exit_code == 0, result.output
    data = _json_output(result)
    assert data["chunks_created"] > 0
    assert data["files_indexed"] > 0


def test_status_before_indexing_returns_not_indexed(
    runner: CliRunner, sample_project: Path
) -> None:
    result = runner.invoke(cli, ["status", "--project", str(sample_project)])

    assert result.exit_code == 0, result.output
    data = _json_output(result)
    assert data["indexed"] is False
    assert data["chunk_count"] == 0


def test_status_after_indexing_returns_indexed(
    runner: CliRunner, sample_project: Path
) -> None:
    runner.invoke(cli, ["index", "--project", str(sample_project), "--docs-dir", "."])

    result = runner.invoke(cli, ["status", "--project", str(sample_project)])

    assert result.exit_code == 0, result.output
    data = _json_output(result)
    assert data["indexed"] is True
    assert data["chunk_count"] > 0


def test_query_after_indexing_returns_json_results(
    runner: CliRunner, sample_project: Path
) -> None:
    runner.invoke(cli, ["index", "--project", str(sample_project), "--docs-dir", "."])

    result = runner.invoke(
        cli,
        [
            "query",
            "authentication",
            "--project",
            str(sample_project),
            "--docs-dir",
            ".",
            "--format",
            "json",
        ],
    )

    assert result.exit_code == 0, result.output
    data = _json_output(result)
    assert data["query"] == "authentication"
    assert data["count"] > 0
    assert len(data["results"]) > 0


def test_purge_deletes_index_after_confirmation(runner: CliRunner, sample_project: Path) -> None:
    runner.invoke(cli, ["index", "--project", str(sample_project), "--docs-dir", "."])

    result = runner.invoke(cli, ["purge", "--yes", "--project", str(sample_project)])

    assert result.exit_code == 0, result.output
    data = _json_output(result)
    assert data["success"] is True
    assert data["purged"] is True

    status = runner.invoke(cli, ["status", "--project", str(sample_project)])
    assert status.exit_code == 0, status.output
    status_data = _json_output(status)
    assert status_data["indexed"] is False
