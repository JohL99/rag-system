# Agentic RAG system

## Idea

- An agentic "brain" system.
- A RAG system that sits between a project's `docs/` directory and an AI agent.
- The agent queries the system with a natural-language question.
- The system returns only the relevant excerpts from the markdown files, preserving the agent's context window.

## Locked-in Decisions

### 1. Agent Integration Shape

- **Primary:** MCP server exposing `query_docs` and `index_docs` tools (plus `docs://{project}` resources).
- **Secondary:** HTTP REST/JSON API (FastAPI) for non-MCP consumers.
- **Tertiary:** CLI wrapper (`rag query`, `rag index`) for scripts and CI.
- **Non-goal:** Language-specific library import as the only interface.

### 2. Embedding & Retrieval Stack

- **Default backend:** `sentence-transformers/all-MiniLM-L6-v2` + ChromaDB (local, offline, CPU-friendly).
- **Abstraction layer:** LiteLLM-style embedding client so backends are swappable without changing retrieval logic.
- **Supported alternatives:** Ollama embedding endpoints; cloud APIs (OpenAI, Cohere, etc.).

### 3. Chunking Strategy

- **Primary rule:** Split by markdown heading hierarchy (`#`, `##`, `###`, etc.). Each chunk starts at a heading and includes content until the next heading of the same or higher level.
- **Size guardrail:** Enforce a maximum chunk size of approximately **256 tokens** (~1024 characters). Configurable per project.
- **Subdivision:** If a section exceeds the max size, first try splitting by the next deeper heading level. If still too large, split by paragraph windows with a **1-sentence overlap**.
- **Frontmatter:** Parse YAML frontmatter and attach it as chunk metadata only; do not embed it unless it contains substantive project context.
- **What to avoid:** Pure fixed-size-only chunking and pure semantic-only chunking without heading awareness.

### 4. Context Assembly

- **Only mode supported:** Raw top-k snippets with full citation metadata.
- The RAG system is a **retriever only** and never calls a separate LLM for synthesis.
- The consuming agent performs all reasoning from the returned snippets.
- Every result includes:
  - `file`: path relative to project root.
  - `section`: heading chain (e.g., `["## Auth", "### Login"]`).
  - `content`: exact chunk text.
  - `score`: similarity score or distance.
  - `metadata`: document-level frontmatter attached to the chunk (empty object if none).
- Default `top_k = 5`, configurable per query.
- **Non-goal:** Synthesized answer modes (`answer`, `both`) that require an additional LLM call by the RAG system.

### 5. Index Lifecycle

- **Default:** On-demand re-indexing via `rag index` CLI or `index_docs` API/MCP call.
- The consuming agent decides when to re-index.
- Under the hood, the indexer uses content hashes to update only changed, new, or deleted files.
- Returns a compact status: files indexed, chunks created, time taken, per-file errors.
- **Non-goal:** File watchers, git hooks, or CI-only indexing as the default behavior.

### 6. Output Format

- **Canonical format:** Structured JSON containing query metadata and an array of result snippets.
- Each snippet includes:
  - `file`: path relative to project root.
  - `section`: heading chain.
  - `content`: exact chunk text.
  - `score`: similarity score or distance.
  - `metadata`: document-level frontmatter (empty object if none).
- Example:

```json
{
  "query": "what are the auth rules",
  "project": "/path/to/project",
  "count": 3,
  "results": [
    {
      "file": "docs/auth.md",
      "section": ["## Authentication", "### Login flow"],
      "content": "Users must authenticate via OIDC...",
      "score": 0.912,
      "metadata": {
        "title": "Authentication Guide",
        "tags": ["auth", "security"]
      }
    }
  ]
}
```

- The CLI may render this JSON as markdown for human readability.
- Errors are returned as typed JSON objects; never raw stack traces.
- **Non-goal:** Plain markdown-only as the canonical format.

### 7. Scope and File Types

- **MVP supports `.md` files only**, plus a root-level `README.md` automatically.
- Default docs directory: `{project_root}/docs/`.
- Root-level `README.md` means `{project_root}/README.md`, not inside the docs directory.
- Configurable `include` glob for future extensibility; default: `["**/*.md", "README.md"]`.
- Exclude build artifacts, lock files, binaries, images, and code files.
- **Non-goal at MVP:** `.mdx`, code comments, PDFs, Word, HTML, or other binary/document formats.

### 8. Deployment Model

- **MVP is a single-user local tool** running on the developer's machine.
- Primary transport: stdio MCP server.
- Secondary transport: local FastAPI HTTP server.
- No authentication, multi-tenancy, or network deployment at MVP.
- Multi-user/shared service deployment is an explicit post-MVP direction, not a parallel build target.

### 9. Project Identification, Multi-Project Support, and Persistence Layout

- **Project identification:** A project is identified by its project root directory.
  - Default: the directory where the agent or CLI was started (`cwd`).
  - Override: explicit `project_path` argument in CLI, HTTP API, and MCP calls.
  - **No walk-up discovery.** The system never searches above the specified project root.
- **Docs directory:** Default `{project_root}/docs`, configurable per project.
- **Multi-project support:** One running instance serves multiple projects, each isolated by a stable project key.
- **Project key:** SHA-256 hash of the canonical absolute project root path (truncated to 16 characters).
- **Persistence base directory:** `~/.rag/` (overridable via `RAG_DATA_DIR` environment variable).
- **Per-project storage:**
  - ChromaDB data directory: `~/.rag/projects/{project_key}/chromadb/`
  - ChromaDB collection name: `docs` (single collection per project)
  - Incremental hashes: `~/.rag/projects/{project_key}/hashes.json`
  - Per-project config: `~/.rag/projects/{project_key}/config.yaml`
- If the default `docs/` directory does not exist, return a typed error instead of searching elsewhere.

### 10. Metadata and Frontmatter Handling

- Parse YAML frontmatter per file and attach it as metadata to every chunk from that file.
- Return frontmatter in query results as a `metadata` object per snippet.
- Do not include frontmatter in the embedded text by default.
- Truncate large frontmatter values at index time (default 1 KB per value).
- **Non-goal at MVP:** Frontmatter-driven ranking, filtering, or boosting.

### 11. Ranking and Retrieval Tuning

- **MVP retrieval:** Cosine-similarity semantic search with default `top_k = 5`.
- Maximum `top_k` allowed: 20.
- Exposed query parameters:
  - `top_k`: number of results (default 5).
  - `docs_dir`: override default `docs/` path within project root.
  - `include`: file inclusion glob override.
  - `exclude`: file exclusion glob override.
  - `max_chunk_size`: chunk size limit per query/project.
- **Non-goal at MVP:** Hybrid keyword search, cross-encoder re-ranking, metadata filtering, query rewriting, result deduplication, or hierarchical MMR.

### 12. CLI / API Command Surface

- **CLI subcommands:**
  - `rag query "..."` — Query the project's docs.
  - `rag index` — Re-index the project's docs.
  - `rag status` — Show index status for the project.
  - `rag purge` — Delete the project's index.
- **CLI flags:**
  - `--project PATH` / `-p PATH` — Override project root.
  - `--docs-dir DIR` / `-d DIR` — Override docs directory within project.
  - `--top-k N` / `-k N` — Number of results.
  - `--include GLOB` — Include glob override.
  - `--exclude GLOB` — Exclude glob override.
  - `--max-chunk-size N` — Chunk size override.
  - `--data-dir DIR` — Override `RAG_DATA_DIR`.
  - `--format {json,markdown}` / `-f {json,markdown}` — Output rendering for `query`.
- **HTTP API endpoints:**
  - `POST /query` — Query a project.
  - `POST /index` — Re-index a project.
  - `GET /status` — Get project index status.
  - `POST /purge` — Delete project index.
- **MCP tools:**
  - `query_docs` — Maps to `POST /query`.
  - `index_docs` — Maps to `POST /index`.
  - `docs_status` — Maps to `GET /status`.
  - `purge_docs` — Maps to `POST /purge`.
- All interfaces share the same core parameters: `project_path`, `docs_dir`, `top_k`, `include`, `exclude`, `max_chunk_size`.

### 13. Dependency Management and Packaging

- **Build tool:** `setuptools` configured in `pyproject.toml`.
- **Layout:** src-layout with package at `src/rag_system/`.
- **Package manager:** `uv` with `uv.lock`.
- **Python version:** `>=3.10`.
- **Console script entry point:** `rag = "rag_system.cli:main"`.
- **Dependency groups:**
  - Core: `fastapi`, `chromadb`, `sentence-transformers`, `pydantic`, `pyyaml`, `click`, `python-frontmatter`, `mcp`.
  - Optional: `ollama`, `openai` for alternate embedding backends.
  - Dev: `pytest`, `pytest-asyncio`, `httpx`, `ruff`.
- **Non-goal at MVP:** Publishing to PyPI; using Poetry or Hatch as primary tools.

### 14. Testing Strategy

- **Unit tests:** Chunking, markdown parsing, frontmatter extraction, project-key derivation, incremental hash computation.
- **Integration tests:** Index a fixture docs directory, query it, verify returned snippets and citation metadata.
- **CLI tests:** Invoke `rag query`, `rag index`, `rag status`, `rag purge` via Click runner or subprocess and assert JSON output.
- **HTTP API tests:** Use `httpx` TestClient against the FastAPI app.
- **Fixtures:** `tests/fixtures/sample-docs/` with representative markdown files, frontmatter, nested headings, and excluded files.
- **Test runner:** `pytest` with `pytest-asyncio`; organize under `tests/unit/` and `tests/integration/`.
- Use `tmp_path` for temporary data directories to avoid polluting `~/.rag`.
- **Non-goal at MVP:** End-to-end tests against real agents, load/performance tests, fuzzing.

### 15. Error Response Shape

- **Canonical error format:** Typed JSON object.

```json
{
  "success": false,
  "error": {
    "type": "docs_dir_not_found",
    "message": "Docs directory not found: /path/to/project/docs"
  }
}
```

- **Error type taxonomy:**
  - `docs_dir_not_found` — configured docs directory does not exist.
  - `index_not_found` — query called before any index exists for the project.
  - `index_failed` — embedding or storage failed during indexing.
  - `invalid_project_path` — project path is not a directory or is unreadable.
  - `invalid_query` — empty or too-long query.
  - `invalid_top_k` — `top_k` out of allowed range.
  - `embedding_backend_error` — configured embedding backend failed.
  - `purge_failed` — deleting the project index failed (e.g., permissions).
  - `internal_error` — catch-all for unexpected failures.
- **Behavior rules:**
  - CLI prints structured error to stderr as JSON by default; `--format markdown` renders a short human-readable line.
  - HTTP returns the same JSON body with an appropriate status code.
  - MCP returns an MCP-level error containing the same typed object.
  - Never include stack traces, raw exceptions, or internal paths in consumer-facing responses.
- Server/CLI logging may include full tracebacks for debugging, but these stay server-side.

## Open Implementation Decisions

None remaining.

