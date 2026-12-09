"""Integration tests for the MCP stdio server."""

import json
from pathlib import Path

import pytest
from mcp.server.fastmcp import FastMCP

from rag_system.mcp_server import _data_dir, register_tools
from rag_system.router import RagRouter


def _tool_result_text(result) -> str:
    """Extract the JSON text from a FastMCP call_tool result."""
    # FastMCP 1.x returns a list of TextContent; v2 returns a CallToolResult.
    content = getattr(result, "content", result)
    return content[0].text


def _tool_result_json(result) -> dict:
    return json.loads(_tool_result_text(result))


@pytest.fixture
def sample_project() -> Path:
    return Path("tests/fixtures/sample-docs").resolve()


@pytest.fixture
def mcp_server(backend, tmp_path: Path):
    """Build a FastMCP server wired to a shared backend and temp data directory."""
    server = FastMCP("test-rag")
    register_tools(server, router=RagRouter(embedding_backend=backend), data_dir=str(tmp_path))
    return server


@pytest.fixture(autouse=True)
def override_rag_data_dir(monkeypatch, tmp_path: Path):
    """Keep each test hermetic by pointing RAG_DATA_DIR at a temp directory."""
    monkeypatch.setenv("RAG_DATA_DIR", str(tmp_path))


def test_data_dir_reads_environment(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("RAG_DATA_DIR", str(tmp_path))
    assert _data_dir() == str(tmp_path)


def test_data_dir_returns_none_when_unset(monkeypatch):
    monkeypatch.delenv("RAG_DATA_DIR", raising=False)
    assert _data_dir() is None


@pytest.mark.anyio
async def test_tools_are_registered(mcp_server: FastMCP) -> None:
    tools = await mcp_server.list_tools()
    names = {tool.name for tool in tools}
    assert names == {"query_docs", "index_docs", "docs_status", "purge_docs"}


@pytest.mark.anyio
async def test_index_docs_indexes_fixture(mcp_server: FastMCP, sample_project: Path) -> None:
    result = await mcp_server.call_tool(
        "index_docs",
        {"project_path": str(sample_project), "docs_dir": "."},
    )
    data = _tool_result_json(result)

    assert data["files_indexed"] > 0
    assert data["chunks_created"] > 0
    assert data["project"] == str(sample_project)


@pytest.mark.anyio
async def test_docs_status_reflects_index_state(mcp_server: FastMCP, sample_project: Path) -> None:
    before = _tool_result_json(
        await mcp_server.call_tool(
            "docs_status",
            {"project_path": str(sample_project)},
        )
    )
    assert before["indexed"] is False
    assert before["file_count"] == 0

    await mcp_server.call_tool(
        "index_docs",
        {"project_path": str(sample_project), "docs_dir": "."},
    )

    after = _tool_result_json(
        await mcp_server.call_tool(
            "docs_status",
            {"project_path": str(sample_project)},
        )
    )
    assert after["indexed"] is True
    assert after["chunk_count"] > 0
    assert after["file_count"] > 0


@pytest.mark.anyio
async def test_query_docs_returns_results_after_indexing(
    mcp_server: FastMCP, sample_project: Path
) -> None:
    await mcp_server.call_tool(
        "index_docs",
        {"project_path": str(sample_project), "docs_dir": "."},
    )

    result = await mcp_server.call_tool(
        "query_docs",
        {
            "query": "authentication",
            "project_path": str(sample_project),
            "docs_dir": ".",
            "top_k": 3,
        },
    )
    data = _tool_result_json(result)

    assert data["query"] == "authentication"
    assert data["count"] > 0
    assert len(data["results"]) > 0


@pytest.mark.anyio
async def test_query_docs_missing_docs_dir_returns_error(
    mcp_server: FastMCP, tmp_path: Path
) -> None:
    empty_project = tmp_path / "empty-project"
    empty_project.mkdir()

    result = await mcp_server.call_tool(
        "query_docs",
        {"query": "test", "project_path": str(empty_project)},
    )
    data = _tool_result_json(result)

    assert data["success"] is False
    assert data["error"]["type"] == "docs_dir_not_found"


@pytest.mark.anyio
async def test_purge_docs_deletes_index(mcp_server: FastMCP, sample_project: Path) -> None:
    await mcp_server.call_tool(
        "index_docs",
        {"project_path": str(sample_project), "docs_dir": "."},
    )

    result = await mcp_server.call_tool(
        "purge_docs",
        {"project_path": str(sample_project)},
    )
    data = _tool_result_json(result)

    assert data["success"] is True
    assert data["purged"] is True

    status = _tool_result_json(
        await mcp_server.call_tool(
            "docs_status",
            {"project_path": str(sample_project)},
        )
    )
    assert status["indexed"] is False
