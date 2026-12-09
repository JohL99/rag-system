"""MCP stdio server for the Agentic RAG system.

Exposes the shared RagRouter over the Model Context Protocol using stdio
transport so any MCP client can query, index, check status, and purge project
documentation indexes.
"""

import asyncio
import os

from mcp.server.fastmcp import FastMCP

from rag_system.exceptions import RagSystemError
from rag_system.models import IndexRequest, QueryRequest
from rag_system.router import RagRouter


def _data_dir() -> str | None:
    """Return the configured RAG data directory, if any."""
    return os.environ.get("RAG_DATA_DIR")


class _ToolHandlers:
    """Thin MCP tool wrappers around a RagRouter instance."""

    def __init__(self, router: RagRouter, data_dir: str | None):
        self.router = router
        self.data_dir = data_dir

    async def query_docs(
        self,
        query: str,
        project_path: str | None = None,
        top_k: int = 5,
        docs_dir: str = "docs",
    ) -> dict:
        try:
            request = QueryRequest(
                project_path=project_path,
                query=query,
                top_k=top_k,
                docs_dir=docs_dir,
            )
            response = self.router.query(request, data_dir=self.data_dir)
            return response.model_dump()
        except RagSystemError as exc:
            return exc.to_dict()
        except Exception as exc:  # noqa: BLE001
            return RagSystemError(f"Unexpected error in query_docs: {exc}").to_dict()

    async def index_docs(
        self,
        project_path: str | None = None,
        docs_dir: str = "docs",
    ) -> dict:
        try:
            request = IndexRequest(
                project_path=project_path,
                docs_dir=docs_dir,
            )
            result = self.router.index(request, data_dir=self.data_dir)
            return result.model_dump()
        except RagSystemError as exc:
            return exc.to_dict()
        except Exception as exc:  # noqa: BLE001
            return RagSystemError(f"Unexpected error in index_docs: {exc}").to_dict()

    async def docs_status(self, project_path: str | None = None) -> dict:
        try:
            result = self.router.status(project_path=project_path, data_dir=self.data_dir)
            return result.model_dump()
        except RagSystemError as exc:
            return exc.to_dict()
        except Exception as exc:  # noqa: BLE001
            return RagSystemError(f"Unexpected error in docs_status: {exc}").to_dict()

    async def purge_docs(self, project_path: str | None = None) -> dict:
        try:
            result = self.router.purge(project_path=project_path, data_dir=self.data_dir)
            return result.model_dump()
        except RagSystemError as exc:
            return exc.to_dict()
        except Exception as exc:  # noqa: BLE001
            return RagSystemError(f"Unexpected error in purge_docs: {exc}").to_dict()


def register_tools(
    server: FastMCP,
    router: RagRouter,
    data_dir: str | None,
) -> None:
    """Register the RAG tool handlers on a FastMCP server."""
    handlers = _ToolHandlers(router, data_dir)
    server.add_tool(handlers.query_docs)
    server.add_tool(handlers.index_docs)
    server.add_tool(handlers.docs_status)
    server.add_tool(handlers.purge_docs)


async def _main() -> None:
    """Async implementation of the MCP server entry point."""
    server = FastMCP("agentic-rag")
    register_tools(server, router=RagRouter(), data_dir=_data_dir())
    await server.run_stdio_async()


def main() -> None:
    """Synchronous console-script entry point for `rag-mcp`."""
    asyncio.run(_main())
