"""Shared router logic for the Agentic RAG system.

The router centralizes validation, project resolution, and dispatch so that
CLI, HTTP, and MCP entry points do not duplicate business logic.
"""

import shutil

import chromadb
from chromadb.errors import NotFoundError

from rag_system.config import ProjectConfig
from rag_system.embeddings import EmbeddingBackend, SentenceTransformerBackend
from rag_system.exceptions import IndexFailedError, PurgeError, RagSystemError, RetrievalError
from rag_system.indexer import Indexer
from rag_system.models import (
    IndexRequest,
    IndexResult,
    IndexStatus,
    PurgeResult,
    QueryRequest,
    QueryResponse,
)
from rag_system.retriever import Retriever


class RagRouter:
    """Centralized dispatcher for RAG query/index/status/purge operations."""

    def __init__(self, embedding_backend: EmbeddingBackend | None = None):
        self.embedding_backend = embedding_backend or SentenceTransformerBackend()

    @staticmethod
    def _config(
        request: IndexRequest | QueryRequest | None = None,
        project_path: str | None = None,
        data_dir: str | None = None,
    ) -> ProjectConfig:
        """Resolve a ProjectConfig from request fields or explicit arguments."""
        if request is not None:
            project_path = project_path or request.project_path

        kwargs: dict[str, object] = {}
        if request is not None:
            kwargs["docs_dir"] = request.docs_dir
            kwargs["include"] = request.include or "**/*.md"
            kwargs["exclude"] = request.exclude
            kwargs["max_chunk_size"] = request.max_chunk_size

        return ProjectConfig.resolve(
            project_path=project_path,
            data_dir=data_dir,
            **kwargs,
        )

    def query(
        self,
        request: QueryRequest,
        data_dir: str | None = None,
    ) -> QueryResponse:
        """Resolve the project config and run a semantic query."""
        config = self._config(request, data_dir=data_dir)
        config.require_docs_dir()
        try:
            retriever = Retriever(config, self.embedding_backend)
        except RagSystemError:
            raise
        except Exception as exc:
            raise RetrievalError(f"Failed to initialize retriever: {exc}") from exc

        try:
            return retriever.query(request.query, top_k=request.top_k)
        except RagSystemError:
            raise
        except Exception as exc:
            raise RetrievalError(f"Failed to query project docs: {exc}") from exc

    def index(
        self,
        request: IndexRequest,
        data_dir: str | None = None,
    ) -> IndexResult:
        """Resolve the project config and run the incremental indexer."""
        config = self._config(request, data_dir=data_dir)
        try:
            indexer = Indexer(config, self.embedding_backend)
        except RagSystemError:
            raise
        except Exception as exc:
            raise IndexFailedError(f"Failed to initialize indexer: {exc}") from exc

        try:
            return indexer.run()
        except RagSystemError:
            raise
        except Exception as exc:
            raise IndexFailedError(f"Failed to index project docs: {exc}") from exc

    def status(
        self,
        project_path: str | None = None,
        data_dir: str | None = None,
    ) -> IndexStatus:
        """Check whether the project has an existing 'docs' ChromaDB collection."""
        config = self._config(project_path=project_path, data_dir=data_dir)

        if not config.project_data_dir.exists():
            return IndexStatus(project=str(config.project_path), indexed=False)

        try:
            client = chromadb.PersistentClient(path=str(config.chroma_dir))
            collection = client.get_collection("docs")
            chunk_count = collection.count()
            return IndexStatus(
                project=str(config.project_path),
                indexed=True,
                file_count=config.indexed_file_count(),
                chunk_count=chunk_count,
            )
        except NotFoundError:
            return IndexStatus(project=str(config.project_path), indexed=False)
        except Exception as exc:
            raise IndexFailedError(f"Failed to check index status: {exc}") from exc

    def purge(
        self,
        project_path: str | None = None,
        data_dir: str | None = None,
    ) -> PurgeResult:
        """Delete all persisted data for a project."""
        config = self._config(project_path=project_path, data_dir=data_dir)

        try:
            if config.project_data_dir.exists():
                shutil.rmtree(config.project_data_dir)
        except RagSystemError:
            raise
        except Exception as exc:
            raise PurgeError(f"Failed to purge project index: {exc}") from exc

        return PurgeResult(
            success=True,
            project=str(config.project_path),
            purged=True,
        )
