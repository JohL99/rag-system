from pydantic import ValidationError

from rag_system.models import (
    ErrorDetail,
    ErrorResponse,
    IndexRequest,
    IndexResult,
    IndexStatus,
    QueryRequest,
    QueryResponse,
    Snippet,
)


def test_top_k_bounds():
    assert QueryRequest(query="x", top_k=5).top_k == 5


def test_top_k_too_large():
    try:
        QueryRequest(query="x", top_k=25)
    except ValidationError as e:
        assert "top_k" in str(e)


def test_query_min_length():
    try:
        QueryRequest(query="")
    except ValidationError as e:
        assert "query" in str(e)


def test_query_max_length():
    try:
        QueryRequest(query="x" * 4097)
    except ValidationError as e:
        assert "query" in str(e)


def test_max_chunk_size_minimum():
    try:
        QueryRequest(query="x", max_chunk_size=127)
    except ValidationError as e:
        assert "max_chunk_size" in str(e)


def test_max_chunk_size_valid():
    assert QueryRequest(query="x", max_chunk_size=128).max_chunk_size == 128


def test_index_request_defaults():
    request = IndexRequest()
    assert request.docs_dir == "docs"
    assert request.include == "**/*.md"
    assert request.exclude is None
    assert request.max_chunk_size == 1024
    assert request.project_path is None


def test_index_request_validation():
    try:
        IndexRequest(max_chunk_size=64)
    except ValidationError as e:
        assert "max_chunk_size" in str(e)


def test_snippet_defaults():
    snippet = Snippet(
        file="docs/auth.md",
        section=["## Authentication", "### Login"],
        content="Users must authenticate via OIDC.",
        score=0.912,
    )
    assert snippet.metadata == {}


def test_query_response_serialization():
    snippet = Snippet(
        file="docs/auth.md",
        section=["## Authentication"],
        content="Login required.",
        score=0.5,
    )
    response = QueryResponse(
        query="auth rules",
        project="/path/to/project",
        count=1,
        results=[snippet],
    )
    data = response.model_dump(mode="json")
    assert data["query"] == "auth rules"
    assert data["count"] == 1
    assert data["results"][0]["file"] == "docs/auth.md"


def test_error_response_with_error_detail():
    detail = ErrorDetail(type="invalid_query", message="query is empty")
    response = ErrorResponse(error=detail)
    data = response.model_dump(mode="json")
    assert data["success"] is False
    assert data["error"] == {"type": "invalid_query", "message": "query is empty"}


def test_error_response_with_dict():
    response = ErrorResponse(error={"type": "internal_error", "message": "something failed"})
    data = response.model_dump(mode="json")
    assert data["success"] is False
    assert data["error"] == {"type": "internal_error", "message": "something failed"}


def test_index_status_defaults():
    status = IndexStatus(project="my_project", indexed=False)
    assert status.project == "my_project"
    assert status.indexed is False
    assert status.file_count == 0
    assert status.chunk_count == 0
    assert status.last_indexed_at is None


def test_index_result_defaults():
    result = IndexResult(project="my_project", files_indexed=3, chunks_created=12, duration_ms=250)
    assert result.project == "my_project"
    assert result.files_seen == 0
    assert result.files_indexed == 3
    assert result.chunks_created == 12
    assert result.duration_ms == 250
    assert result.errors == []
    assert result.up_to_date is False
    data = result.model_dump(mode="json")
    assert data["files_seen"] == 0
    assert data["up_to_date"] is False
    assert data["errors"] == []
