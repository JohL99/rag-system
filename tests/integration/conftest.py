"""Shared integration-test fixtures."""

import pytest

from rag_system.embeddings import SentenceTransformerBackend


@pytest.fixture(scope="session")
def backend():
    """Load the embedding model once per test session."""
    return SentenceTransformerBackend()
