"""End-to-end integration test exercising the full CLI index-query flow."""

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


def test_end_to_end_cli(runner: CliRunner, sample_project: Path) -> None:
    """Index the sample docs and query for authentication content via the CLI."""
    index_result = runner.invoke(
        cli,
        ["index", "--project", str(sample_project), "--docs-dir", "."],
    )
    assert index_result.exit_code == 0, index_result.output
    index_data = _json_output(index_result)
    assert index_data["chunks_created"] > 0
    assert index_data["files_indexed"] > 0

    query_result = runner.invoke(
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
    assert query_result.exit_code == 0, query_result.output
    data = _json_output(query_result)
    assert data["query"] == "authentication"
    assert data["count"] > 0
    assert any("auth" in snippet["file"].lower() for snippet in data["results"])


def test_exclude_glob_skips_archive_directory(runner: CliRunner, sample_project: Path) -> None:
    """An exclude glob prevents the archive/old.md fixture from being indexed."""
    index_result = runner.invoke(
        cli,
        [
            "index",
            "--project",
            str(sample_project),
            "--docs-dir",
            ".",
            "--exclude",
            "archive/**",
        ],
    )
    assert index_result.exit_code == 0, index_result.output
    index_data = _json_output(index_result)
    assert index_data["chunks_created"] > 0
    assert index_data["files_indexed"] > 0

    query_result = runner.invoke(
        cli,
        [
            "query",
            "legacy authentication",
            "--project",
            str(sample_project),
            "--docs-dir",
            ".",
            "--format",
            "json",
        ],
    )
    assert query_result.exit_code == 0, query_result.output
    data = _json_output(query_result)
    assert data["count"] > 0
    assert not any("archive" in snippet["file"].lower() for snippet in data["results"])
    assert any("auth" in snippet["file"].lower() for snippet in data["results"])
