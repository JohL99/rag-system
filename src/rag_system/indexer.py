"""Incremental indexer that stores document embeddings in ChromaDB."""

import hashlib
import json
import time
from pathlib import Path

import chromadb

from rag_system.chunker import Chunk, chunk_markdown_file
from rag_system.config import ProjectConfig
from rag_system.embeddings import EmbeddingBackend
from rag_system.exceptions import IndexFailedError
from rag_system.models import IndexResult


class Indexer:
    def __init__(self, config: ProjectConfig, backend: EmbeddingBackend):
        self.config = config
        self.backend = backend
        try:
            self.config.ensure_data_dir()
            self.client = chromadb.PersistentClient(path=str(self.config.chroma_dir))
            self.collection = self.client.get_or_create_collection(
                "docs", metadata={"hnsw:space": "cosine"}
            )
        except Exception as exc:
            raise IndexFailedError(
                f"Failed to initialize ChromaDB index for project: {exc}"
            ) from exc

    def _compute_hash(self, path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def _load_hashes(self) -> dict:
        if self.config.hashes_path.exists():
            return json.loads(self.config.hashes_path.read_text())
        return {}

    def _save_hashes(self, hashes: dict) -> None:
        self.config.hashes_path.write_text(json.dumps(hashes, indent=2))

    def _collect_files(self) -> list[Path]:
        files: set[Path] = set()

        docs_dir = self.config.docs_dir_path
        if docs_dir.is_dir():
            pattern = self.config.include or "**/*.md"
            for path in docs_dir.rglob(pattern):
                if not path.is_file():
                    continue
                if self.config.exclude and path.match(self.config.exclude):
                    continue
                files.add(path.resolve())

        readme = self.config.project_path / "README.md"
        if readme.is_file():
            files.add(readme.resolve())

        return sorted(files)

    @staticmethod
    def _format_document(chunk: Chunk) -> str:
        return "\n".join([*chunk.section, chunk.content])

    def _delete_existing_chunks(self, rel_id: str) -> None:
        try:
            existing = self.collection.get(where={"file": rel_id}, include=[])["ids"]
        except Exception as exc:
            raise IndexFailedError(f"Failed to query existing chunks: {exc}") from exc

        if existing:
            try:
                self.collection.delete(ids=existing)
            except Exception as exc:
                raise IndexFailedError(f"Failed to delete stale chunks: {exc}") from exc

    def run(self) -> IndexResult:
        start = time.time()
        files = self._collect_files()
        if not files:
            self.config.require_docs_dir()

        try:
            stored_hashes = self._load_hashes()
        except Exception as exc:
            raise IndexFailedError(f"Failed to load index hashes: {exc}") from exc

        current_hashes: dict[str, str] = {}
        files_seen = len(files)
        files_indexed = 0
        chunks_created = 0
        errors: list[str] = []

        for path in files:
            try:
                file_hash = self._compute_hash(path)
                rel_id = str(path.relative_to(self.config.project_path))

                if stored_hashes.get(str(path)) == file_hash:
                    current_hashes[str(path)] = file_hash
                    continue

                chunks = chunk_markdown_file(path, max_chunk_size=self.config.max_chunk_size)
                if not chunks:
                    self._delete_existing_chunks(rel_id)
                    current_hashes[str(path)] = file_hash
                    continue

                texts = [self._format_document(chunk) for chunk in chunks]
                ids = [f"{rel_id}::{i}" for i in range(len(chunks))]
                metadatas = [
                    {
                        "file": rel_id,
                        "section": json.dumps(chunk.section),
                        "metadata": json.dumps(chunk.metadata),
                    }
                    for chunk in chunks
                ]
                embeddings = self.backend.embed_documents(texts)

                self._delete_existing_chunks(rel_id)

                try:
                    self.collection.upsert(
                        ids=ids,
                        embeddings=embeddings,
                        metadatas=metadatas,
                        documents=texts,
                    )
                except Exception as exc:
                    raise IndexFailedError(f"Failed to store chunks for {rel_id}: {exc}") from exc

                current_hashes[str(path)] = file_hash
                files_indexed += 1
                chunks_created += len(chunks)
            except Exception as exc:  # noqa: BLE001 - per-file failures are recorded and surfaced in the result
                errors.append(f"{path}: {exc}")

        # Delete embeddings for files that no longer exist.
        try:
            all_ids = self.collection.get(include=[])["ids"]
        except Exception as exc:
            raise IndexFailedError(f"Failed to list existing chunks: {exc}") from exc

        for old_id in all_ids:
            file_part = old_id.rsplit("::", 1)[0]
            file_abs = str(self.config.project_path / file_part)
            if file_abs not in current_hashes:
                try:
                    self.collection.delete(ids=[old_id])
                except Exception as exc:
                    raise IndexFailedError(f"Failed to delete removed-file chunks: {exc}") from exc

        try:
            self._save_hashes(current_hashes)
        except Exception as exc:
            raise IndexFailedError(f"Failed to save index hashes: {exc}") from exc

        duration_ms = int((time.time() - start) * 1000)

        return IndexResult(
            project=str(self.config.project_path),
            files_seen=files_seen,
            files_indexed=files_indexed,
            chunks_created=chunks_created,
            duration_ms=duration_ms,
            errors=errors,
        )
