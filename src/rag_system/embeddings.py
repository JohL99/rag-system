"""Embedding backend abstraction."""

from abc import ABC, abstractmethod

from rag_system.exceptions import EmbeddingBackendError


class EmbeddingBackend(ABC):
    """Abstract interface for pluggable text embedding models."""

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string into a dense vector."""
        ...

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of document strings into dense vectors."""
        ...


class SentenceTransformerBackend(EmbeddingBackend):
    """Embedding backend backed by a sentence-transformers model."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.model_name = model_name
        try:
            self._model = self._create_model(model_name)
        except Exception as exc:
            raise EmbeddingBackendError(
                f"Failed to load embedding model '{model_name}': {exc}"
            ) from exc

    @property
    def model(self) -> object:
        """Read-only access to the loaded sentence-transformers model."""
        return self._model

    @staticmethod
    def _import_sentence_transformers():
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc:
            raise EmbeddingBackendError(
                f"sentence-transformers is not installed or cannot be imported: {exc}"
            ) from exc
        return SentenceTransformer

    def _create_model(self, model_name: str):
        return self._import_sentence_transformers()(model_name)

    def _encode(self, texts: list[str]) -> object:
        try:
            return self._model.encode(texts, convert_to_numpy=True)
        except Exception as exc:
            raise EmbeddingBackendError(f"Failed to embed text: {exc}") from exc

    def embed_query(self, text: str) -> list[float]:
        return self._encode([text])[0].tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        embeddings = self._encode(texts)
        return [embedding.tolist() for embedding in embeddings]
