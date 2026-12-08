"""Semantic retriever that queries document embeddings stored in ChromaDB."""

import json

import chromadb
from chromadb.errors import NotFoundError

from rag_system.config import ProjectConfig
from rag_system.embeddings import EmbeddingBackend
from rag_system.exceptions import (
    IndexNotFoundError,
    InvalidTopKError,
    RagSystemError,
    RetrievalError,
)
from rag_system.models import QueryResponse, Snippet


class Retriever:
    """Query a project's indexed markdown documents using semantic search."""

    def __init__(self, config: ProjectConfig, backend: EmbeddingBackend):
        self.config = config
        self.backend = backend
        try:
            self.config.ensure_data_dir()
            self.client = chromadb.PersistentClient(path=str(self.config.chroma_dir))
        except Exception as exc:
            raise RetrievalError(f"Failed to initialize ChromaDB retriever client: {exc}") from exc

    def _get_collection(self) -> chromadb.Collection:
        try:
            return self.client.get_collection("docs")
        except NotFoundError as exc:
            raise IndexNotFoundError(str(self.config.project_path)) from exc
        except Exception as exc:
            raise RetrievalError(f"Failed to access ChromaDB collection: {exc}") from exc

    def query(self, query: str, top_k: int = 5) -> QueryResponse:
        """Retrieve the most relevant snippets for *query*."""
        try:
            top_k = max(1, min(20, int(top_k)))
        except (TypeError, ValueError) as exc:
            raise InvalidTopKError(f"Invalid top_k value: {top_k!r}") from exc

        collection = self._get_collection()

        try:
            query_embedding = self.backend.embed_query(query)
        except RagSystemError:
            raise
        except Exception as exc:
            raise RetrievalError(f"Failed to embed query: {exc}") from exc

        try:
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                include=["metadatas", "documents", "distances"],
            )
        except Exception as exc:
            raise RetrievalError(f"Failed to query ChromaDB: {exc}") from exc

        snippets: list[Snippet] = []
        ids = results.get("ids", [[]])[0] or []
        distances = results.get("distances", [[]])[0] or []
        metadatas = results.get("metadatas", [[]])[0] or []
        documents = results.get("documents", [[]])[0] or []

        for i, doc_id in enumerate(ids):
            metadata = metadatas[i] if i < len(metadatas) else {}
            content = documents[i] if i < len(documents) else ""
            distance = distances[i] if i < len(distances) else 0.0

            section_raw = metadata.get("section") if metadata else "[]"
            extra_raw = metadata.get("metadata") if metadata else "{}"
            section_raw = section_raw if section_raw is not None else "[]"
            extra_raw = extra_raw if extra_raw is not None else "{}"

            try:
                section = json.loads(section_raw) if isinstance(section_raw, str) else section_raw
                extra = json.loads(extra_raw) if isinstance(extra_raw, str) else extra_raw
            except json.JSONDecodeError as exc:
                raise RetrievalError(f"Failed to deserialize metadata for {doc_id}: {exc}") from exc

            snippets.append(
                Snippet(
                    file=metadata.get("file", "") if metadata else "",
                    section=section,
                    content=content,
                    score=max(
                        0.0, min(1.0, 1.0 - float(distance))
                    ),  # cosine distance -> similarity
                    metadata=extra,
                )
            )

        return QueryResponse(
            query=query,
            project=str(self.config.project_path),
            count=len(snippets),
            results=snippets,
        )
