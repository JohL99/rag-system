"""End-to-end integration test exercising the full CLI index-query flow."""

from pathlib import Path

from click.testing import CliRunner

from rag_system.cli import cli
from tests.integration.conftest import json_output


def test_end_to_end_cli(runner: CliRunner, sample_project: Path) -> None:
    """Index the sample docs and query for authentication content via the CLI."""
    index_result = runner.invoke(
        cli,
        ["index", "--project", str(sample_project), "--docs-dir", "."],
    )
    assert index_result.exit_code == 0, index_result.output
    index_data = json_output(index_result)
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
    data = json_output(query_result)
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
    index_data = json_output(index_result)
    assert index_data["chunks_created"] > 0
    assert index_data["files_indexed"] > 0

    # Query with text that is unique to the excluded archive fixture.
    query_result = runner.invoke(
        cli,
        [
            "query",
            "custom token format shared secret",
            "--project",
            str(sample_project),
            "--docs-dir",
            ".",
            "--format",
            "json",
        ],
    )
    assert query_result.exit_code == 0, query_result.output
    data = json_output(query_result)
    assert not any("archive" in snippet["file"].lower() for snippet in data["results"])
    # The auth.md fixture should still surface because it is not excluded.
    assert any("auth" in snippet["file"].lower() for snippet in data["results"])
