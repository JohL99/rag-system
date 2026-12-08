from unittest.mock import patch

import pytest

from rag_system.embeddings import EmbeddingBackend, SentenceTransformerBackend
from rag_system.exceptions import EmbeddingBackendError


@pytest.fixture(scope="session")
def backend():
    return SentenceTransformerBackend(model_name="all-MiniLM-L6-v2")


def test_embed_query(backend):
    vector = backend.embed_query("hello world")
    assert isinstance(vector, list)
    assert len(vector) == 384


def test_embed_documents(backend):
    vectors = backend.embed_documents(["a", "b", "c"])
    assert len(vectors) == 3
    assert all(len(v) == 384 for v in vectors)


def test_embed_documents_returns_empty_list_for_empty_input(backend):
    vectors = backend.embed_documents([])
    assert vectors == []


def test_backend_implements_embedding_backend(backend):
    assert isinstance(backend, EmbeddingBackend)


def test_embed_query_values_are_floats(backend):
    vector = backend.embed_query("hello world")
    assert all(isinstance(value, float) for value in vector)


def test_embed_documents_values_are_floats(backend):
    vectors = backend.embed_documents(["a", "b"])
    assert all(isinstance(value, float) for vector in vectors for value in vector)


def test_default_model_and_public_model_property(backend):
    assert backend.model is not None
    assert backend.model_name == "all-MiniLM-L6-v2"
    vector = backend.embed_query("hello world")
    assert len(vector) == 384


def test_embed_query_single_document(backend):
    vectors = backend.embed_documents(["only one"])
    assert len(vectors) == 1
    assert len(vectors[0]) == 384


def test_import_error_translates_to_embedding_backend_error():
    with (
        patch.object(
            SentenceTransformerBackend,
            "_import_sentence_transformers",
            side_effect=ImportError("no module"),
        ),
        pytest.raises(EmbeddingBackendError),
    ):
        SentenceTransformerBackend()


def test_model_load_error_translates_to_embedding_backend_error():
    with (
        patch("sentence_transformers.SentenceTransformer", side_effect=RuntimeError("boom")),
        pytest.raises(EmbeddingBackendError),
    ):
        SentenceTransformerBackend(model_name="all-MiniLM-L6-v2")


def test_embed_query_error_translates_to_embedding_backend_error(backend):
    with (
        patch.object(backend.model, "encode", side_effect=ValueError("bad input")),
        pytest.raises(EmbeddingBackendError),
    ):
        backend.embed_query("hello")


def test_embed_documents_error_translates_to_embedding_backend_error(backend):
    with (
        patch.object(backend.model, "encode", side_effect=ValueError("bad input")),
        pytest.raises(EmbeddingBackendError),
    ):
        backend.embed_documents(["hello", "world"])
