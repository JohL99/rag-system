class RagSystemError(Exception):
    type: str = "internal_error"

    def __init__(self, message: str):
        self.message = message
        super().__init__(message)

    def to_dict(self) -> dict:
        return {"success": False, "error": {"type": self.type, "message": self.message}}


class DocsDirNotFoundError(RagSystemError):
    type = "docs_dir_not_found"

    def __init__(self, path: str):
        super().__init__(f"Docs directory not found: {path}")


class IndexNotFoundError(RagSystemError):
    type = "index_not_found"

    def __init__(self, project: str):
        super().__init__(f"No index found for project: {project}. Run `rag index` first.")


class RetrievalError(RagSystemError):
    type = "retrieval_error"


class IndexFailedError(RagSystemError):
    type = "index_failed"


class InvalidProjectPathError(RagSystemError):
    type = "invalid_project_path"


class InvalidQueryError(RagSystemError):
    type = "invalid_query"


class InvalidTopKError(RagSystemError):
    type = "invalid_top_k"


class EmbeddingBackendError(RagSystemError):
    type = "embedding_backend_error"


class PurgeError(RagSystemError):
    type = "purge_failed"
