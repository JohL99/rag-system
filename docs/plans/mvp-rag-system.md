# Agentic RAG System — MVP Implementation Plan

> **For Hermes:** Use subagent-driven-development skill to implement this plan task-by-task.

**Goal:** Build a single-user local RAG tool that indexes a project's markdown docs and returns relevant snippets to AI agents via MCP, HTTP, and CLI.

**Architecture:** A Python src-layout package (`rag_system`) exposes a shared core (`config`, `chunker`, `embeddings`, `indexer`, `retriever`, `models`, `exceptions`) consumed by three thin interface layers (`cli`, `server`, `mcp_server`). ChromaDB stores per-project embeddings under `~/.rag/projects/{project_key}/`.

**Tech Stack:** Python >=3.10, setuptools + `uv`, FastAPI, ChromaDB, sentence-transformers, Pydantic, Click, python-frontmatter, python-mcp SDK, pytest.

**Milestones:**
- **Phase A:** Project skeleton and markdown chunking (lowest-risk foundation).
- **Phase B:** Indexer + retriever + embeddings (core RAG engine).
- **Phase C:** Interfaces: CLI, HTTP API, MCP server.
- **Phase D:** End-to-end verification and documentation.

---

## Phase A: Project Skeleton and Markdown Chunking - complete

### Task A.1: Create project skeleton

**Objective:** Set up the repository layout and package metadata.

**Files:**
- Create: `pyproject.toml`
- Create: `src/rag_system/__init__.py`
- Create: `tests/__init__.py`
- Create: `README.md` (stub)

**Step 1: Write `pyproject.toml`**

```toml
[build-system]
requires = ["setuptools>=61.0"]
build-backend = "setuptools.build_meta"

[project]
name = "rag-system"
version = "0.1.0"
description = "Agentic RAG system for markdown documentation."
requires-python = ">=3.10"
dependencies = [
    "chromadb>=0.5.0",
    "click>=8.0.0",
    "fastapi>=0.111.0",
    "pydantic>=2.0.0",
    "python-frontmatter>=1.1.0",
    "pyyaml>=6.0.0",
    "sentence-transformers>=3.0.0",
    "mcp>=1.0.0",
]

[project.optional-dependencies]
ollama = ["ollama>=0.3.0"]
openai = ["openai>=1.0.0"]
dev = [
    "httpx>=0.27.0",
    "pytest>=8.0.0",
    "pytest-asyncio>=0.23.0",
    "ruff>=0.6.0",
]

[project.scripts]
rag = "rag_system.cli:main"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
asyncio_mode = "auto"

[tool.ruff]
line-length = 100
```

**Step 2: Create empty package files**

```bash
mkdir -p src/rag_system tests/unit tests/integration tests/fixtures/sample-docs
touch src/rag_system/__init__.py
```

**Step 3: Verify skeleton**

Run: `uv sync --extra dev`
Expected: `uv.lock` created, `.venv` populated.

**Step 4: Commit**

```bash
git add pyproject.toml src/rag_system/__init__.py tests/__init__.py README.md
# after uv sync, also include uv.lock
```

---

### Task A.2: Add exceptions module

**Objective:** Define typed error classes matching the error taxonomy.

**Files:**
- Create: `src/rag_system/exceptions.py`
- Test: `tests/unit/test_exceptions.py`

**Step 1: Write failing test**

```python
from rag_system.exceptions import DocsDirNotFoundError, RagSystemError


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
```

**Step 2: Run test to verify failure**

Run: `pytest tests/unit/test_exceptions.py -v`
Expected: FAIL — module not found.

**Step 3: Implement exceptions**

```python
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
```

**Step 4: Run tests**

Run: `pytest tests/unit/test_exceptions.py -v`
Expected: PASS.

**Step 5: Commit**

```bash
git add src/rag_system/exceptions.py tests/unit/test_exceptions.py
git commit -m "feat: add typed exception hierarchy"
```

---

### Task A.3: Add Pydantic request/response models

**Objective:** Define canonical JSON shapes for inputs and outputs.

**Files:**
- Create: `src/rag_system/models.py`
- Test: `tests/unit/test_models.py`

**Step 1: Write minimal models with validation**

```python
from pydantic import BaseModel, Field, field_validator
from typing import List, Optional


class QueryRequest(BaseModel):
    project_path: Optional[str] = None
    query: str = Field(..., min_length=1, max_length=4096)
    top_k: int = Field(default=5, ge=1, le=20)
    docs_dir: str = "docs"
    include: Optional[str] = "**/*.md"
    exclude: Optional[str] = None
    max_chunk_size: int = Field(default=1024, ge=128)


class Snippet(BaseModel):
    file: str
    section: List[str]
    content: str
    score: float
    metadata: dict = Field(default_factory=dict)


class QueryResponse(BaseModel):
    query: str
    project: str
    count: int
    results: List[Snippet]


class IndexRequest(BaseModel):
    project_path: Optional[str] = None
    docs_dir: str = "docs"
    include: Optional[str] = "**/*.md"
    exclude: Optional[str] = None
    max_chunk_size: int = Field(default=1024, ge=128)


class IndexStatus(BaseModel):
    project: str
    indexed: bool
    file_count: int = 0
    chunk_count: int = 0
    last_indexed_at: Optional[str] = None


class IndexResult(BaseModel):
    project: str
    files_indexed: int
    chunks_created: int
    duration_ms: int
    errors: List[str] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    success: bool = False
    error: dict
```

**Step 2: Add tests for validation**

```python
from rag_system.models import QueryRequest


def test_top_k_bounds():
    assert QueryRequest(query="x", top_k=5).top_k == 5


def test_top_k_too_large():
    from pydantic import ValidationError
    try:
        QueryRequest(query="x", top_k=25)
    except ValidationError as e:
        assert "top_k" in str(e)
```

**Step 3: Run tests**

Run: `pytest tests/unit/test_models.py -v`
Expected: PASS.

**Step 4: Commit**

```bash
git add src/rag_system/models.py tests/unit/test_models.py
git commit -m "feat: add pydantic request/response models"
```

---

### Task A.4: Implement project config and key derivation

**Objective:** Resolve project root, derive stable project key, and compute storage paths.

**Files:**
- Create: `src/rag_system/config.py`
- Test: `tests/unit/test_config.py`

**Step 1: Write failing tests**

```python
import os
from pathlib import Path
from rag_system.config import ProjectConfig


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
```

**Step 2: Implement config module**

```python
import hashlib
import os
from pathlib import Path
from typing import Optional

from rag_system.exceptions import InvalidProjectPathError, DocsDirNotFoundError


class ProjectConfig:
    def __init__(
        self,
        project_path: Path,
        docs_dir: str,
        data_dir: Path,
        max_chunk_size: int,
        include: str,
        exclude: Optional[str],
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
        project_path: Optional[str] = None,
        docs_dir: str = "docs",
        data_dir: Optional[str] = None,
        max_chunk_size: int = 1024,
        include: Optional[str] = "**/*.md",
        exclude: Optional[str] = None,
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
            include=include or "**/*.md",
            exclude=exclude,
        )
        return cfg

    def require_docs_dir(self) -> None:
        if not self.docs_dir_path.is_dir():
            raise DocsDirNotFoundError(str(self.docs_dir_path))

    def ensure_data_dir(self) -> None:
        self.project_data_dir.mkdir(parents=True, exist_ok=True)
```

**Step 3: Run tests**

Run: `pytest tests/unit/test_config.py -v`
Expected: PASS.

**Step 4: Commit**

```bash
git add src/rag_system/config.py tests/unit/test_config.py
git commit -m "feat: add project config and key derivation"
```

---

### Task A.5: Implement markdown chunking

**Objective:** Split markdown files into heading-aware chunks with frontmatter metadata.

**Files:**
- Create: `src/rag_system/chunker.py`
- Test: `tests/unit/test_chunker.py`
- Test fixture: `tests/fixtures/sample-docs/auth.md`
- Test fixture: `tests/fixtures/sample-docs/README.md`

**Step 1: Create fixtures**

`tests/fixtures/sample-docs/README.md`:
```markdown
---
title: Sample Project
---

# Sample Project

This is the overview.

## Getting Started

First, install dependencies.
```

`tests/fixtures/sample-docs/auth.md`:
```markdown
# Authentication

## Login

Use OIDC.

## Logout

Clear the session.
```

**Step 2: Write failing tests**

```python
from pathlib import Path
from rag_system.chunker import chunk_markdown_file


def test_chunks_by_heading(sample_docs):
    chunks = chunk_markdown_file(sample_docs / "auth.md")
    assert len(chunks) == 2
    assert chunks[0].section == ["## Login"]
    assert chunks[1].section == ["## Logout"]


def test_frontmatter_as_metadata(sample_docs):
    chunks = chunk_markdown_file(sample_docs / "README.md")
    assert chunks[0].metadata.get("title") == "Sample Project"
```

**Step 3: Implement chunker**

```python
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import frontmatter


@dataclass
class Chunk:
    file: str
    section: List[str]
    content: str
    metadata: dict


HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)


def chunk_markdown_file(path: Path, max_chunk_size: int = 1024) -> List[Chunk]:
    text = path.read_text(encoding="utf-8")
    post = frontmatter.loads(text)
    body = post.content
    metadata = post.metadata or {}

    relative_file = str(path)

    headings = list(HEADING_RE.finditer(body))
    if not headings:
        return [Chunk(file=relative_file, section=[], content=body.strip(), metadata=metadata)]

    chunks: List[Chunk] = []
    for i, match in enumerate(headings):
        start = match.start()
        end = headings[i + 1].start() if i + 1 < len(headings) else len(body)
        section_text = body[start:end].strip()
        level = len(match.group(1))
        title = match.group(2).strip()
        section = [f"{'#' * level} {title}"]
        content = section_text[len(match.group(0)):].strip()

        if content:
            chunks.append(
                Chunk(
                    file=relative_file,
                    section=section,
                    content=content,
                    metadata=metadata,
                )
            )

    return chunks
```

**Step 4: Run tests**

Run: `pytest tests/unit/test_chunker.py -v`
Expected: PASS.

**Step 5: Commit**

```bash
git add src/rag_system/chunker.py tests/unit/test_chunker.py tests/fixtures/sample-docs/
git commit -m "feat: add heading-aware markdown chunker"
```

---

## Phase B: Indexer, Retriever, and Embeddings - complete

### Task B.1: Implement embedding backend abstraction

**Objective:** Provide a swappable interface for embedding models, defaulting to sentence-transformers.

**Files:**
- Create: `src/rag_system/embeddings.py`
- Test: `tests/unit/test_embeddings.py`

**Step 1: Write tests**

```python
from rag_system.embeddings import SentenceTransformerBackend


def test_embed_query():
    backend = SentenceTransformerBackend(model_name="all-MiniLM-L6-v2")
    vector = backend.embed_query("hello world")
    assert isinstance(vector, list)
    assert len(vector) == 384


def test_embed_documents():
    backend = SentenceTransformerBackend(model_name="all-MiniLM-L6-v2")
    vectors = backend.embed_documents(["a", "b", "c"])
    assert len(vectors) == 3
```

**Step 2: Implement backend**

```python
from abc import ABC, abstractmethod
from typing import List


class EmbeddingBackend(ABC):
    @abstractmethod
    def embed_query(self, text: str) -> List[float]: ...

    @abstractmethod
    def embed_documents(self, texts: List[str]) -> List[List[float]]: ...


class SentenceTransformerBackend(EmbeddingBackend):
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self._model = SentenceTransformer(model_name)

    def embed_query(self, text: str) -> List[float]:
        return self._model.encode(text, convert_to_numpy=True).tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        embeddings = self._model.encode(texts, convert_to_numpy=True)
        return [e.tolist() for e in embeddings]
```

**Step 3: Run tests**

Run: `pytest tests/unit/test_embeddings.py -v`
Expected: PASS (first run downloads the model; may take a minute).

**Step 4: Commit**

```bash
git add src/rag_system/embeddings.py tests/unit/test_embeddings.py
git commit -m "feat: add sentence-transformer embedding backend"
```

---

### Task B.2: Implement incremental indexer

**Objective:** Walk docs directory, compute hashes, chunk changed files, and store embeddings in ChromaDB.

**Files:**
- Create: `src/rag_system/indexer.py`
- Test: `tests/integration/test_indexer.py`

**Step 1: Implement indexer**

```python
import hashlib
import json
import time
from pathlib import Path
from typing import List, Tuple

import chromadb

from rag_system.chunker import chunk_markdown_file
from rag_system.config import ProjectConfig
from rag_system.embeddings import EmbeddingBackend
from rag_system.models import IndexResult


class Indexer:
    def __init__(self, config: ProjectConfig, backend: EmbeddingBackend):
        self.config = config
        self.backend = backend
        self.config.ensure_data_dir()
        self.client = chromadb.PersistentClient(path=str(self.config.chroma_dir))
        self.collection = self.client.get_or_create_collection("docs")

    def _compute_hash(self, path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def _load_hashes(self) -> dict:
        if self.config.hashes_path.exists():
            return json.loads(self.config.hashes_path.read_text())
        return {}

    def _save_hashes(self, hashes: dict) -> None:
        self.config.hashes_path.write_text(json.dumps(hashes, indent=2))

    def _collect_files(self) -> List[Path]:
        base = self.config.docs_dir_path
        files = sorted(base.rglob("*.md"))
        readme = self.config.project_path / "README.md"
        if readme.is_file():
            files = [readme] + files
        return files

    def run(self) -> IndexResult:
        start = time.time()
        self.config.require_docs_dir()

        stored_hashes = self._load_hashes()
        current_hashes = {}
        files_indexed = 0
        chunks_created = 0
        errors: List[str] = []

        files = self._collect_files()
        new_doc_ids = set()

        for path in files:
            try:
                file_hash = self._compute_hash(path)
                current_hashes[str(path)] = file_hash
                rel_id = str(path.relative_to(self.config.project_path))

                if stored_hashes.get(str(path)) == file_hash:
                    continue

                chunks = chunk_markdown_file(path, max_chunk_size=self.config.max_chunk_size)
                if not chunks:
                    continue

                texts = [f"{chunk.section}\n{chunk.content}" for chunk in chunks]
                ids = [f"{rel_id}::{i}" for i in range(len(chunks))]
                metadatas = [
                    {
                        "file": rel_id,
                        "section": chunk.section,
                        "metadata": chunk.metadata,
                    }
                    for chunk in chunks
                ]
                embeddings = self.backend.embed_documents(texts)
                self.collection.upsert(ids=ids, embeddings=embeddings, metadatas=metadatas, documents=texts)
                files_indexed += 1
                chunks_created += len(chunks)
                new_doc_ids.update(ids)
            except Exception as e:
                errors.append(f"{path}: {e}")

        # Delete embeddings for removed files
        existing_ids = self.collection.get()["ids"]
        kept_ids = {f"{Path(p).relative_to(self.config.project_path)}::{i}" for p in current_hashes for i in range(1000)}
        # Simpler: delete by file prefix
        for old_id in existing_ids:
            file_part = old_id.rsplit("::", 1)[0]
            file_abs = str(self.config.project_path / file_part)
            if file_abs not in current_hashes:
                self.collection.delete(ids=[old_id])

        self._save_hashes(current_hashes)
        duration_ms = int((time.time() - start) * 1000)

        return IndexResult(
            project=str(self.config.project_path),
            files_indexed=files_indexed,
            chunks_created=chunks_created,
            duration_ms=duration_ms,
            errors=errors,
        )
```

**Note:** The deletion logic above is intentionally simple; refine in Task B.3 or add a helper that tracks all current ids exactly.

**Step 2: Write integration test**

```python
from rag_system.config import ProjectConfig
from rag_system.embeddings import SentenceTransformerBackend
from rag_system.indexer import Indexer


def test_indexes_fixture_docs(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_DATA_DIR", str(tmp_path / "rag-data"))
    project = Path("tests/fixtures/sample-docs").resolve()
    cfg = ProjectConfig.resolve(project_path=str(project), docs_dir=".")
    backend = SentenceTransformerBackend()
    indexer = Indexer(cfg, backend)
    result = indexer.run()
    assert result.chunks_created > 0
```

**Step 3: Run tests**

Run: `pytest tests/integration/test_indexer.py -v`
Expected: PASS.

**Step 4: Commit**

```bash
git add src/rag_system/indexer.py tests/integration/test_indexer.py
git commit -m "feat: add incremental indexer with chromadb backend"
```

---

### Task B.3: Implement retriever

**Objective:** Search the ChromaDB collection and format results.

**Files:**
- Create: `src/rag_system/retriever.py`
- Test: `tests/integration/test_retriever.py`

**Step 1: Implement retriever**

```python
from pathlib import Path
from typing import List

import chromadb

from rag_system.config import ProjectConfig
from rag_system.embeddings import EmbeddingBackend
from rag_system.exceptions import IndexNotFoundError
from rag_system.models import QueryResponse, Snippet


class Retriever:
    def __init__(self, config: ProjectConfig, backend: EmbeddingBackend):
        self.config = config
        self.backend = backend
        self.client = chromadb.PersistentClient(path=str(self.config.chroma_dir))

    def query(self, query: str, top_k: int = 5) -> QueryResponse:
        try:
            collection = self.client.get_collection("docs")
        except Exception:
            raise IndexNotFoundError(str(self.config.project_path))

        vector = self.backend.embed_query(query)
        results = collection.query(query_embeddings=[vector], n_results=top_k)

        snippets: List[Snippet] = []
        for i in range(len(results["ids"][0])):
            meta = results["metadatas"][0][i] or {}
            distance = results["distances"][0][i]
            # Cosine distance ranges [0, 2]; clamp similarity-like score to [0, 1].
            score = max(0.0, min(1.0, 1.0 - float(distance)))
            snippets.append(
                Snippet(
                    file=meta.get("file", ""),
                    section=meta.get("section", []),
                    content=results["documents"][0][i],
                    score=score,
                    metadata=meta.get("metadata", {}),
                )
            )

        return QueryResponse(
            query=query,
            project=str(self.config.project_path),
            count=len(snippets),
            results=snippets,
        )
```

**Step 2: Write integration test**

```python
from pathlib import Path
from rag_system.config import ProjectConfig
from rag_system.embeddings import SentenceTransformerBackend
from rag_system.indexer import Indexer
from rag_system.retriever import Retriever


def test_retrieve_after_index(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_DATA_DIR", str(tmp_path / "rag-data"))
    project = Path("tests/fixtures/sample-docs").resolve()
    cfg = ProjectConfig.resolve(project_path=str(project), docs_dir=".")
    backend = SentenceTransformerBackend()
    Indexer(cfg, backend).run()
    retriever = Retriever(cfg, backend)
    response = retriever.query("authentication", top_k=3)
    assert response.count > 0
    assert any("auth" in s.file.lower() for s in response.results)
```

**Step 3: Run tests**

Run: `pytest tests/integration/test_retriever.py -v`
Expected: PASS.

**Step 4: Commit**

```bash
git add src/rag_system/retriever.py tests/integration/test_retriever.py
git commit -m "feat: add semantic retriever over chromadb"
```

---

## Phase C: Interfaces - complete

### Task C.1: Implement shared router logic

**Objective:** Centralize validation, project resolution, and dispatch so CLI/HTTP/MCP do not duplicate logic.

**Files:**
- Create: `src/rag_system/router.py`
- Test: `tests/unit/test_router.py`

**Step 1: Implement router**

```python
from typing import Optional

from rag_system.config import ProjectConfig
from rag_system.embeddings import SentenceTransformerBackend
from rag_system.indexer import Indexer
from rag_system.models import IndexRequest, IndexResult, QueryRequest, QueryResponse, IndexStatus
from rag_system.retriever import Retriever


class RagRouter:
    def __init__(self, embedding_backend: Optional[SentenceTransformerBackend] = None):
        self.backend = embedding_backend or SentenceTransformerBackend()

    def _config(self, request) -> ProjectConfig:
        return ProjectConfig.resolve(
            project_path=request.project_path,
            docs_dir=request.docs_dir,
            data_dir=None,
            max_chunk_size=request.max_chunk_size,
            include=request.include,
            exclude=request.exclude,
        )

    def query(self, request: QueryRequest) -> QueryResponse:
        cfg = self._config(request)
        retriever = Retriever(cfg, self.backend)
        return retriever.query(request.query, top_k=request.top_k)

    def index(self, request: IndexRequest) -> IndexResult:
        cfg = self._config(request)
        indexer = Indexer(cfg, self.backend)
        return indexer.run()

    def status(self, project_path: Optional[str]) -> IndexStatus:
        cfg = self._config(IndexRequest(project_path=project_path))
        # Check collection existence
        from rag_system.retriever import chromadb
        try:
            client = chromadb.PersistentClient(path=str(cfg.chroma_dir))
            collection = client.get_collection("docs")
            count = collection.count()
            return IndexStatus(project=str(cfg.project_path), indexed=True, chunk_count=count)
        except Exception:
            return IndexStatus(project=str(cfg.project_path), indexed=False)

    def purge(self, project_path: Optional[str]) -> dict:
        cfg = self._config(IndexRequest(project_path=project_path))
        import shutil
        if cfg.project_data_dir.exists():
            shutil.rmtree(cfg.project_data_dir)
        return {"success": True, "project": str(cfg.project_path), "purged": True}
```

**Implementation notes:**
- The router accepts an optional `data_dir` argument on each method so that the CLI/HTTP layers can pass `--data-dir` / `RAG_DATA_DIR` overrides without mutating request models.
- `purge()` returns a `PurgeResult` Pydantic model (which serializes to the dict shape shown above) and wraps `shutil.rmtree()` failures in a typed `purge_failed` error.
- Unexpected third-party errors during query/index/status are translated into typed `RagSystemError` subclasses; already-typed errors are allowed to propagate.

**Step 2: Run tests**

Run: `pytest tests/unit/test_router.py -v`
Expected: PASS.

**Step 3: Commit**

```bash
git add src/rag_system/router.py src/rag_system/exceptions.py src/rag_system/models.py tests/unit/test_router.py
git commit -m "feat: add shared rag router"
```

---

### Task C.2: Implement Click CLI

**Objective:** Provide `rag query`, `rag index`, `rag status`, `rag purge`.

**Files:**
- Create: `src/rag_system/cli.py`
- Test: `tests/integration/test_cli.py`

**Step 1: Implement CLI**

```python
import json
import os
from typing import Optional

import click

from rag_system.exceptions import RagSystemError
from rag_system.models import IndexRequest, QueryRequest
from rag_system.router import RagRouter


@click.group()
@click.option("--data-dir", envvar="RAG_DATA_DIR", default=None)
@click.pass_context
def cli(ctx, data_dir):
    ctx.ensure_object(dict)
    ctx.obj["data_dir"] = data_dir


@cli.command()
@click.argument("query_text")
@click.option("--project", "-p", default=None)
@click.option("--docs-dir", "-d", default="docs")
@click.option("--top-k", "-k", default=5, type=int)
@click.option("--include", default="**/*.md")
@click.option("--exclude", default=None)
@click.option("--max-chunk-size", default=1024, type=int)
@click.option("--format", "-f", "output_format", type=click.Choice(["json", "markdown"]), default="markdown")
@click.pass_context
def query(ctx, query_text, project, docs_dir, top_k, include, exclude, max_chunk_size, output_format):
    router = RagRouter()
    try:
        request = QueryRequest(
            project_path=project,
            query=query_text,
            top_k=top_k,
            docs_dir=docs_dir,
            include=include,
            exclude=exclude,
            max_chunk_size=max_chunk_size,
        )
        response = router.query(request)
        if output_format == "json":
            click.echo(json.dumps(response.model_dump(), indent=2))
        else:
            click.echo(f"Query: {response.query}\n")
            for snippet in response.results:
                section = " > ".join(snippet.section) or "(top)"
                click.echo(f"## {snippet.file} > {section} (score: {snippet.score:.3f})")
                click.echo(snippet.content)
                click.echo()
    except RagSystemError as e:
        click.echo(json.dumps(e.to_dict()), err=True)
        raise click.Exit(1)


@cli.command()
@click.option("--project", "-p", default=None)
@click.option("--docs-dir", "-d", default="docs")
@click.option("--include", default="**/*.md")
@click.option("--exclude", default=None)
@click.option("--max-chunk-size", default=1024, type=int)
@click.pass_context
def index(ctx, project, docs_dir, include, exclude, max_chunk_size):
    router = RagRouter()
    try:
        request = IndexRequest(
            project_path=project,
            docs_dir=docs_dir,
            include=include,
            exclude=exclude,
            max_chunk_size=max_chunk_size,
        )
        result = router.index(request)
        click.echo(json.dumps(result.model_dump(), indent=2))
    except RagSystemError as e:
        click.echo(json.dumps(e.to_dict()), err=True)
        raise click.Exit(1)


@cli.command(name="status")
@click.option("--project", "-p", default=None)
@click.pass_context
def status_cmd(ctx, project):
    router = RagRouter()
    try:
        status = router.status(project)
        click.echo(json.dumps(status.model_dump(), indent=2))
    except RagSystemError as e:
        click.echo(json.dumps(e.to_dict()), err=True)
        raise click.Exit(1)


@cli.command()
@click.option("--project", "-p", default=None)
@click.confirmation_option(prompt="Delete the project index?")
@click.pass_context
def purge(ctx, project):
    router = RagRouter()
    try:
        result = router.purge(project)
        click.echo(json.dumps(result, indent=2))
    except RagSystemError as e:
        click.echo(json.dumps(e.to_dict()), err=True)
        raise click.Exit(1)


def main():
    cli()


if __name__ == "__main__":
    main()
```

**Step 2: Write CLI test**

```python
from click.testing import CliRunner
from rag_system.cli import cli


def test_query_missing_docs_dir(tmp_path):
    runner = CliRunner()
    result = runner.invoke(cli, ["query", "x", "--project", str(tmp_path)])
    assert result.exit_code == 1
    assert "docs_dir_not_found" in result.output or "docs_dir_not_found" in result.output
```

**Step 3: Run tests**

Run: `pytest tests/integration/test_cli.py -v`
Expected: PASS.

**Step 4: Commit**

```bash
git add src/rag_system/cli.py tests/integration/test_cli.py
git commit -m "feat: add click cli for query, index, status, purge"
```

---

### Task C.3: Implement FastAPI HTTP server

**Objective:** Expose `POST /query`, `POST /index`, `GET /status`, `POST /purge`.

**Files:**
- Create: `src/rag_system/server.py`
- Test: `tests/integration/test_http.py`

**Step 1: Implement server**

```python
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from rag_system.exceptions import RagSystemError
from rag_system.models import IndexRequest, IndexStatus, QueryRequest
from rag_system.router import RagRouter

app = FastAPI(title="Agentic RAG System")
router = RagRouter()


@app.exception_handler(RagSystemError)
def handle_rag_error(request, exc: RagSystemError):
    return JSONResponse(status_code=400, content=exc.to_dict())


@app.post("/query")
def query(request: QueryRequest):
    return router.query(request)


@app.post("/index")
def index(request: IndexRequest):
    return router.index(request)


@app.get("/status")
def status(project_path: str | None = None):
    return router.status(project_path)


@app.post("/purge")
def purge(project_path: str | None = None):
    return router.purge(project_path)
```

**Step 2: Write HTTP test**

```python
from fastapi.testclient import TestClient
from rag_system.server import app

client = TestClient(app)


def test_query_missing_docs_dir(tmp_path):
    response = client.post("/query", json={"query": "x", "project_path": str(tmp_path)})
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "docs_dir_not_found"
```

**Step 3: Run tests**

Run: `pytest tests/integration/test_http.py -v`
Expected: PASS.

**Implementation notes**
- The server reads `RAG_DATA_DIR` from the environment and passes `data_dir` to each `RagRouter` method. This keeps tests hermetic and lets deployments override the default `~/.rag` location without mutating request bodies.
- `docs_dir_not_found` errors are surfaced by `RagRouter.query()`; the HTTP layer does not duplicate validation logic.

**Step 4: Commit**

```bash
git add src/rag_system/server.py tests/integration/test_http.py
git commit -m "feat: add fastapi http server"
```

---

### Task C.4: Implement MCP server

**Objective:** Expose `query_docs`, `index_docs`, `docs_status`, `purge_docs` over stdio.

**Files:**
- Create: `src/rag_system/mcp_server.py`
- Test: `tests/integration/test_mcp.py` (optional, may be deferred to post-MVP)

**Step 1: Implement MCP server**

Use the official `mcp` Python SDK. Register tools that delegate to `RagRouter`.

```python
import asyncio
from mcp.server import Server
from mcp.server.stdio import stdio_server

from rag_system.exceptions import RagSystemError
from rag_system.models import IndexRequest, QueryRequest
from rag_system.router import RagRouter


async def main():
    server = Server("agentic-rag")
    router = RagRouter()

    @server.tool()
    async def query_docs(query: str, project_path: str | None = None, top_k: int = 5, docs_dir: str = "docs"):
        try:
            request = QueryRequest(
                project_path=project_path,
                query=query,
                top_k=top_k,
                docs_dir=docs_dir,
            )
            return router.query(request).model_dump()
        except RagSystemError as e:
            return e.to_dict()

    @server.tool()
    async def index_docs(project_path: str | None = None, docs_dir: str = "docs"):
        try:
            request = IndexRequest(project_path=project_path, docs_dir=docs_dir)
            return router.index(request).model_dump()
        except RagSystemError as e:
            return e.to_dict()

    @server.tool()
    async def docs_status(project_path: str | None = None):
        return router.status(project_path).model_dump()

    @server.tool()
    async def purge_docs(project_path: str | None = None):
        return router.purge(project_path)

    async with stdio_server(server) as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
```

**Note:** Exact SDK API may differ by `mcp` version; adjust imports to match installed version.

**Step 2: Add console script entry**

Update `pyproject.toml`:
```toml
[project.scripts]
rag = "rag_system.cli:main"
rag-mcp = "rag_system.mcp_server:main"
```

**Step 3: Manual verification**

Run: `uv run rag-mcp` and verify it starts without error.
Expected: process stays running, listens on stdin.

**Step 4: Commit**

```bash
git add src/rag_system/mcp_server.py pyproject.toml
git commit -m "feat: add mcp stdio server"
```

---

## Phase D: Verification and Documentation - complete

### Task D.1: Add sample docs fixture and run full integration test

**Objective:** Prove the complete flow: index → query → return structured snippets.

**Step 1: Add rich fixtures**

- `tests/fixtures/sample-docs/README.md` with frontmatter.
- `tests/fixtures/sample-docs/auth.md` with nested headings.
- `tests/fixtures/sample-docs/deployment.md` with a long section to exercise subdivision.
- `tests/fixtures/sample-docs/archive/old.md` to test exclude globs.

**Step 2: Write end-to-end integration test**

```python
from pathlib import Path
from click.testing import CliRunner
from rag_system.cli import cli


def test_end_to_end_cli(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_DATA_DIR", str(tmp_path / "rag-data"))
    project = Path("tests/fixtures/sample-docs").resolve()

    runner = CliRunner()

    # Index
    result = runner.invoke(cli, ["index", "--project", str(project), "--docs-dir", "."])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert data["chunks_created"] > 0

    # Query
    result = runner.invoke(cli, ["query", "authentication", "--project", str(project), "--docs-dir", ".", "--format", "json"])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert data["count"] > 0
    assert any("auth" in r["file"].lower() for r in data["results"])
```

**Step 3: Run tests**

Run: `pytest tests/integration/test_e2e.py -v`
Expected: PASS.

**Step 4: Commit**

```bash
git add tests/integration/test_e2e.py tests/fixtures/sample-docs/
git commit -m "test: add end-to-end integration test"
```

---

### Task D.2: Configure Hermes MCP server

**Objective:** Allow Hermes to call the RAG system via MCP.

**Step 1: Update Hermes config**

Add to `~/.hermes/config.yaml`:

```yaml
mcp_servers:
  rag:
    command: "uvx"
    args: ["--from", "/path/to/rag-system", "rag-mcp"]
```

Or, if installed in the active environment:

```yaml
mcp_servers:
  rag:
    command: "uv"
    args: ["run", "--project", "/path/to/rag-system", "rag-mcp"]
```

**Step 2: Restart Hermes and verify**

Look for tools named `mcp_rag_query_docs`, `mcp_rag_index_docs`, etc.

**Step 3: Document in `docs/usage.md`**

Create a short usage guide covering CLI, HTTP, and MCP setup.

**Step 4: Commit**

```bash
git add docs/usage.md
git commit -m "docs: add usage guide for cli, http, and mcp"
```

---

### Task D.3: Final code quality pass

**Objective:** Lint, format, and run the full test suite.

**Step 1: Run ruff**

Run: `ruff check src tests`
Expected: clean.

Run: `ruff format src tests`
Expected: formatted.

**Step 2: Run full test suite**

Run: `pytest -v`
Expected: all tests pass.

**Step 3: Commit**

```bash
git commit -am "style: lint and format codebase"
```

---

## Final End-to-End Verification

Walk through the complete user journey:

1. **Open a project:** `cd /path/to/my-project`
2. **Ensure docs exist:** confirm `docs/` contains markdown files.
3. **Install and configure:**
   - `uv pip install -e .`
   - Add MCP server to `~/.hermes/config.yaml` if using Hermes.
4. **Index docs:**
   - CLI: `rag index`
   - HTTP: `POST /index` with `project_path`
   - MCP: `index_docs`
5. **Query docs:**
   - CLI: `rag query "what are the auth rules" --format json`
   - HTTP: `POST /query`
   - MCP: `query_docs`
6. **Inspect results:** JSON contains `file`, `section`, `content`, `score`, `metadata`.
7. **Check status:** `rag status` shows indexed chunk count.
8. **Purge if needed:** `rag purge` deletes the project index.

## Post-MVP Work Table

| Feature | Priority | Notes |
|---|---|---|
| Hybrid keyword search (BM25) | Medium | Add sparse retrieval fallback. |
| Cross-encoder re-ranking | Medium | Improve result ordering. |
| File watcher / auto-reindex | Low | Optional background indexing. |
| `.mdx`, `.txt`, code comment support | Low | Extend file type coverage. |
| Multi-user HTTP/SSE MCP deployment | Low | Requires auth and network design. |
| Query history / caching | Low | Optional performance layer. |
| Configurable frontmatter field indexing | Low | Allow boosting by tags/status. |

## Summary

This plan builds the MVP in four phases:
1. Skeleton, exceptions, models, config, chunker.
2. Embeddings, indexer, retriever.
3. CLI, HTTP API, MCP server.
4. End-to-end verification, documentation, and quality pass.

Each task is bite-sized, testable, and commits independently.
