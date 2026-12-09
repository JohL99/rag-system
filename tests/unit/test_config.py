import os
from pathlib import Path

import pytest

from rag_system.config import ProjectConfig
from rag_system.exceptions import DocsDirNotFoundError, InvalidProjectPathError


def test_default_project_uses_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    os.makedirs(tmp_path / "docs")
    cfg = ProjectConfig.resolve()
    assert cfg.project_path == tmp_path.resolve()


def test_project_key_is_stable(tmp_path):
    cfg1 = ProjectConfig.resolve(project_path=str(tmp_path))
    cfg2 = ProjectConfig.resolve(project_path=str(tmp_path))
    assert cfg1.project_key == cfg2.project_key
    assert len(cfg1.project_key) == 16


def test_docs_dir_path(tmp_path):
    os.makedirs(tmp_path / "docs")
    cfg = ProjectConfig.resolve(project_path=str(tmp_path))
    assert cfg.docs_dir_path == tmp_path / "docs"


def test_invalid_project_path_raises_error(tmp_path):
    file_path = tmp_path / "not_a_dir.txt"
    file_path.write_text("not a directory")
    with pytest.raises(InvalidProjectPathError):
        ProjectConfig.resolve(project_path=str(file_path))


def test_require_docs_dir_raises_when_missing(tmp_path):
    cfg = ProjectConfig.resolve(project_path=str(tmp_path))
    with pytest.raises(DocsDirNotFoundError):
        cfg.require_docs_dir()


def test_ensure_data_dir_creates_project_data_dir(tmp_path):
    data_dir = tmp_path / "data"
    cfg = ProjectConfig.resolve(project_path=str(tmp_path), data_dir=str(data_dir))
    cfg.ensure_data_dir()
    assert cfg.project_data_dir.is_dir()
    assert cfg.project_data_dir == data_dir / "projects" / cfg.project_key


def test_custom_data_dir_resolves(tmp_path):
    custom_data = tmp_path / "custom_data"
    cfg = ProjectConfig.resolve(project_path=str(tmp_path), data_dir=str(custom_data))
    assert cfg.data_dir == custom_data.resolve()


def test_custom_docs_dir_resolves(tmp_path):
    os.makedirs(tmp_path / "notes")
    cfg = ProjectConfig.resolve(project_path=str(tmp_path), docs_dir="notes")
    assert cfg.docs_dir_name == "notes"
    assert cfg.docs_dir_path == tmp_path / "notes"


def test_project_key_length_and_stability(tmp_path):
    cfg1 = ProjectConfig.resolve(project_path=str(tmp_path))
    cfg2 = ProjectConfig.resolve(project_path=str(tmp_path))
    assert len(cfg1.project_key) == 16
    assert cfg1.project_key == cfg2.project_key


def test_indexed_file_count_with_missing_hashes(tmp_path):
    cfg = ProjectConfig.resolve(project_path=str(tmp_path), data_dir=str(tmp_path / "data"))
    assert cfg.indexed_file_count() == 0


def test_indexed_file_count_with_valid_hashes(tmp_path):
    cfg = ProjectConfig.resolve(project_path=str(tmp_path), data_dir=str(tmp_path / "data"))
    cfg.ensure_data_dir()
    cfg.hashes_path.write_text('{"a.md": "hash1", "b.md": "hash2"}')
    assert cfg.indexed_file_count() == 2


def test_indexed_file_count_with_non_dict_hashes(tmp_path):
    cfg = ProjectConfig.resolve(project_path=str(tmp_path), data_dir=str(tmp_path / "data"))
    cfg.ensure_data_dir()
    cfg.hashes_path.write_text('["a.md", "b.md"]')
    assert cfg.indexed_file_count() == 0


def test_indexed_file_count_with_invalid_json(tmp_path):
    cfg = ProjectConfig.resolve(project_path=str(tmp_path), data_dir=str(tmp_path / "data"))
    cfg.ensure_data_dir()
    cfg.hashes_path.write_text("not json")
    assert cfg.indexed_file_count() == 0


def test_indexed_file_count_with_corrupt_bytes(tmp_path):
    cfg = ProjectConfig.resolve(project_path=str(tmp_path), data_dir=str(tmp_path / "data"))
    cfg.ensure_data_dir()
    cfg.hashes_path.write_bytes(b"\xff\xfe")
    assert cfg.indexed_file_count() == 0


def test_indexed_file_count_with_unreadable_file(tmp_path, monkeypatch):
    cfg = ProjectConfig.resolve(project_path=str(tmp_path), data_dir=str(tmp_path / "data"))
    cfg.ensure_data_dir()
    cfg.hashes_path.write_text('{"a.md": "hash1"}')

    def raise_permission_error(*args, **kwargs):
        raise PermissionError("denied")

    monkeypatch.setattr(Path, "read_text", raise_permission_error)
    assert cfg.indexed_file_count() == 0
