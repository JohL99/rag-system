import hashlib
import json
from pathlib import Path

from rag_system.exceptions import DocsDirNotFoundError, InvalidProjectPathError


class ProjectConfig:
    def __init__(
        self,
        project_path: Path,
        docs_dir: str,
        data_dir: Path,
        max_chunk_size: int,
        include: str | None,
        exclude: str | None,
    ):
        self.project_path = project_path.resolve()
        self.docs_dir_name = docs_dir
        self.docs_dir_path = self.project_path / docs_dir
        self.data_dir = data_dir
        self.max_chunk_size = max_chunk_size
        self.include = include or "**/*.md"
        self.exclude = exclude

        canonical = str(self.project_path)
        self.project_key = hashlib.sha256(canonical.encode()).hexdigest()[:16]
        self.project_data_dir = self.data_dir / "projects" / self.project_key
        self.chroma_dir = self.project_data_dir / "chromadb"
        self.hashes_path = self.project_data_dir / "hashes.json"
        self.config_path = self.project_data_dir / "config.yaml"

    @classmethod
    def resolve(
        cls,
        project_path: str | None = None,
        docs_dir: str = "docs",
        data_dir: str | None = None,
        max_chunk_size: int = 1024,
        include: str | None = "**/*.md",
        exclude: str | None = None,
    ) -> "ProjectConfig":
        base = Path(project_path) if project_path else Path.cwd()
        base = base.expanduser().resolve()
        if not base.is_dir():
            raise InvalidProjectPathError(f"Project path is not a directory: {base}")

        data = Path(data_dir).expanduser().resolve() if data_dir else Path.home() / ".rag"

        cfg = cls(
            project_path=base,
            docs_dir=docs_dir,
            data_dir=data,
            max_chunk_size=max_chunk_size,
            include=include,
            exclude=exclude,
        )
        return cfg

    def require_docs_dir(self) -> None:
        if not self.docs_dir_path.is_dir():
            raise DocsDirNotFoundError(str(self.docs_dir_path))

    def ensure_data_dir(self) -> None:
        self.project_data_dir.mkdir(parents=True, exist_ok=True)

    def indexed_file_count(self) -> int:
        """Return the number of files recorded in the persisted hashes file."""
        try:
            if not self.hashes_path.exists():
                return 0
            hashes = json.loads(self.hashes_path.read_text())
            return len(hashes) if isinstance(hashes, dict) else 0
        except (OSError, ValueError):
            # OSError covers missing/unreadable files; ValueError covers JSON
            # decode failures and Unicode decode errors from corrupt bytes.
            return 0
