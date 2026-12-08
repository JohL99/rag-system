import pytest

from rag_system.exceptions import (
    DocsDirNotFoundError,
    EmbeddingBackendError,
    IndexFailedError,
    IndexNotFoundError,
    InvalidProjectPathError,
    InvalidQueryError,
    InvalidTopKError,
    RagSystemError,
)


def test_error_inheritance():
    err = DocsDirNotFoundError("/path")
    assert isinstance(err, RagSystemError)
    assert err.type == "docs_dir_not_found"


def test_error_to_dict():
    err = DocsDirNotFoundError("/path")
    assert err.to_dict() == {
        "success": False,
        "error": {"type": "docs_dir_not_found", "message": "Docs directory not found: /path"},
    }


def test_base_error_type_and_to_dict():
    err = RagSystemError("default message")
    assert err.type == "internal_error"
    assert err.to_dict() == {
        "success": False,
        "error": {"type": "internal_error", "message": "default message"},
    }


def test_index_not_found_error_message_and_to_dict():
    err = IndexNotFoundError("myproject")
    expected_message = "No index found for project: myproject. Run `rag index` first."
    assert str(err) == expected_message
    assert err.message == expected_message
    assert err.type == "index_not_found"
    assert err.to_dict() == {
        "success": False,
        "error": {"type": "index_not_found", "message": expected_message},
    }


@pytest.mark.parametrize(
    "cls,expected_type,message",
    [
        (IndexFailedError, "index_failed", "index failed"),
        (InvalidProjectPathError, "invalid_project_path", "invalid project path"),
        (InvalidQueryError, "invalid_query", "invalid query"),
        (InvalidTopKError, "invalid_top_k", "invalid top k"),
        (EmbeddingBackendError, "embedding_backend_error", "embedding backend error"),
    ],
)
def test_subclass_error(cls, expected_type, message):
    err = cls(message)
    assert isinstance(err, RagSystemError)
    assert err.type == expected_type
    assert err.to_dict() == {
        "success": False,
        "error": {"type": expected_type, "message": message},
    }
