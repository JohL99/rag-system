from pathlib import Path

from rag_system.config import ProjectConfig
from rag_system.indexer import Indexer


def test_indexes_fixture_docs(tmp_path, backend):
    project = Path("tests/fixtures/sample-docs").resolve()
    cfg = ProjectConfig.resolve(
        project_path=str(project),
        docs_dir=".",
        data_dir=str(tmp_path / "rag-data"),
    )
    indexer = Indexer(cfg, backend)

    result = indexer.run()

    assert result.chunks_created > 0
    assert result.files_indexed > 0
    assert result.errors == []

    second = indexer.run()
    assert second.files_indexed == 0
    assert second.chunks_created == 0
