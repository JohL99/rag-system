from pathlib import Path

import pytest

from rag_system.config import ProjectConfig
from rag_system.embeddings import EmbeddingBackend
from rag_system.indexer import Indexer


class FakeBackend(EmbeddingBackend):
    def __init__(
        self,
        dim: int = 384,
        fail_substring: str | None = None,
        fail_first_n: int | None = None,
    ):
        self.dim = dim
        self.fail_substring = fail_substring
        self.fail_first_n = fail_first_n
        self._fail_calls = 0

    def embed_query(self, text: str) -> list[float]:
        return [0.0] * self.dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        should_fail = (
            self.fail_substring
            and any(self.fail_substring in text for text in texts)
            and (self.fail_first_n is None or self._fail_calls < self.fail_first_n)
        )
        if should_fail:
            self._fail_calls += 1
            raise RuntimeError("embedding failed")
        return [[float(i)] * self.dim for i in range(len(texts))]


def _make_config(
    tmp_path: Path,
    project: Path,
    docs_dir: str = "docs",
    max_chunk_size: int = 1024,
) -> ProjectConfig:
    data_dir = tmp_path / "rag-data"
    return ProjectConfig.resolve(
        project_path=str(project),
        docs_dir=docs_dir,
        data_dir=str(data_dir),
        max_chunk_size=max_chunk_size,
    )


@pytest.fixture
def sample_project(tmp_path):
    project = tmp_path / "project"
    docs = project / "docs"
    docs.mkdir(parents=True)
    (docs / "auth.md").write_text("# Auth\n\n## Login\n\nUse OIDC.\n")
    (docs / "README.md").write_text("# Project\n\nOverview.\n")
    (project / "README.md").write_text("# Top README\n\nTop level.\n")
    return project


def test_compute_hash_sha256(tmp_path):
    path = tmp_path / "file.txt"
    path.write_bytes(b"hello")
    project = tmp_path / "project"
    project.mkdir()
    cfg = _make_config(tmp_path, project)
    indexer = Indexer(cfg, FakeBackend())
    assert indexer._compute_hash(path) == (
        "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
    )


def test_hash_roundtrip(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    cfg = _make_config(tmp_path, project)
    indexer = Indexer(cfg, FakeBackend())
    indexer._save_hashes({"a": "1", "b": "2"})
    assert indexer._load_hashes() == {"a": "1", "b": "2"}


def test_collect_files_includes_readme_and_docs(sample_project, tmp_path):
    cfg = _make_config(tmp_path, sample_project)
    indexer = Indexer(cfg, FakeBackend())
    files = indexer._collect_files()
    assert (sample_project / "README.md") in files
    assert (sample_project / "docs" / "auth.md") in files
    assert (sample_project / "docs" / "README.md") in files
    assert len(files) == len(set(files))


def test_run_indexes_files_and_stores_chunks(sample_project, tmp_path):
    cfg = _make_config(tmp_path, sample_project)
    backend = FakeBackend()
    indexer = Indexer(cfg, backend)

    result = indexer.run()

    assert result.project == str(sample_project.resolve())
    assert result.files_seen == 3
    assert result.files_indexed == 3
    assert result.chunks_created > 0
    assert result.errors == []
    assert result.duration_ms >= 0
    assert result.up_to_date is False

    count = indexer.collection.count()
    assert count == result.chunks_created
    stored = indexer.collection.get()
    assert all("::" in id_ for id_ in stored["ids"])
    assert all(meta["file"] for meta in stored["metadatas"])


def test_run_is_incremental_on_unchanged_files(sample_project, tmp_path):
    cfg = _make_config(tmp_path, sample_project)
    backend = FakeBackend()
    indexer = Indexer(cfg, backend)

    first = indexer.run()
    second = indexer.run()

    assert first.files_seen == 3
    assert second.files_seen == 3
    assert second.files_indexed == 0
    assert second.chunks_created == 0
    assert second.up_to_date is True
    assert indexer.collection.count() == first.chunks_created


def test_run_reindexes_changed_file(sample_project, tmp_path):
    cfg = _make_config(tmp_path, sample_project)
    backend = FakeBackend()
    indexer = Indexer(cfg, backend)

    first = indexer.run()

    (sample_project / "docs" / "auth.md").write_text("# Auth\n\n## Login\n\nUse SAML.\n")
    second = indexer.run()

    assert first.files_seen == 3
    assert second.files_seen == 3
    assert second.files_indexed == 1
    assert second.chunks_created > 0
    assert indexer.collection.count() == first.chunks_created


def test_run_removes_stale_chunks_when_file_shrinks(sample_project, tmp_path):
    cfg = _make_config(tmp_path, sample_project, max_chunk_size=30)
    backend = FakeBackend()
    indexer = Indexer(cfg, backend)

    long_file = sample_project / "docs" / "long.md"
    long_file.write_text("# Long\n\n" + "word " * 50 + "\n")
    first = indexer.run()
    original_long_ids = [id_ for id_ in indexer.collection.get()["ids"] if "long.md" in id_]
    assert len(original_long_ids) > 1

    long_file.write_text("# Long\n\nshort.\n")
    second = indexer.run()

    assert first.files_seen == 4
    assert second.files_seen == 4
    assert second.files_indexed == 1
    stored_long_ids = [id_ for id_ in indexer.collection.get()["ids"] if "long.md" in id_]
    assert len(stored_long_ids) == 1
    assert indexer.collection.count() == first.chunks_created - len(original_long_ids) + 1


def test_run_indexes_readme_only_project(tmp_path):
    project = tmp_path / "readme-only"
    project.mkdir()
    (project / "README.md").write_text("# Readme\n\nOnly readme.\n")
    cfg = _make_config(tmp_path, project, docs_dir="docs")
    backend = FakeBackend()
    indexer = Indexer(cfg, backend)

    result = indexer.run()

    assert result.files_seen == 1
    assert result.files_indexed == 1
    assert result.chunks_created == 1
    assert result.errors == []
    assert result.up_to_date is False


def test_run_removes_embeddings_for_deleted_files(sample_project, tmp_path):
    cfg = _make_config(tmp_path, sample_project)
    backend = FakeBackend()
    indexer = Indexer(cfg, backend)

    first = indexer.run()

    (sample_project / "docs" / "auth.md").unlink()
    result = indexer.run()

    assert first.files_seen == 3
    assert result.files_seen == 2
    stored_ids = indexer.collection.get()["ids"]
    assert not any("auth.md" in id_ for id_ in stored_ids)
    assert result.errors == []


def test_run_records_error_for_failed_embedding(sample_project, tmp_path):
    cfg = _make_config(tmp_path, sample_project)
    backend = FakeBackend(fail_substring="BOMB")
    (sample_project / "docs" / "bad.md").write_text("# Bad\n\nBOMB content.\n")
    indexer = Indexer(cfg, backend)

    result = indexer.run()

    assert len(result.errors) == 1
    assert "bad.md" in result.errors[0]
    assert result.files_seen == 4
    assert result.files_indexed == 3
    assert result.chunks_created > 0
    assert result.up_to_date is False


def test_run_retries_failed_file_on_next_run(sample_project, tmp_path):
    cfg = _make_config(tmp_path, sample_project)
    backend = FakeBackend(fail_substring="BOMB", fail_first_n=1)
    (sample_project / "docs" / "bad.md").write_text("# Bad\n\nBOMB content.\n")
    indexer = Indexer(cfg, backend)

    first = indexer.run()
    assert len(first.errors) == 1
    assert "bad.md" in first.errors[0]
    assert first.files_seen == 4
    assert first.files_indexed == 3

    second = indexer.run()
    assert second.files_seen == 4
    assert second.files_indexed == 1
    assert second.chunks_created == 1
    assert second.errors == []
    assert second.up_to_date is False
    stored_ids = indexer.collection.get()["ids"]
    assert any("bad.md" in id_ for id_ in stored_ids)
