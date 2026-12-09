# Agentic RAG System

> A local, single-user retrieval layer between your project's markdown docs and any AI agent.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![uv](https://img.shields.io/badge/uv-managed-purple.svg)](https://docs.astral.sh/uv/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

The Agentic RAG System indexes a project's markdown documentation and returns only the most relevant excerpts to an agent. It keeps the agent's context window small while still giving it accurate, project-specific answers.

```mermaid
graph LR
    A[Project docs] -->|rag index| B[Local vector index]
    C[Agent query] -->|rag query| B
    B --> D[Relevant snippets]
```

## Features

- **Semantic search** over markdown docs using sentence-transformer embeddings.
- **Incremental indexing** — unchanged files are skipped on re-index.
- **Multiple interfaces** — CLI, FastAPI HTTP API, and MCP server.
- **Agent-ready** — ships with an in-repo agent skill and MCP tools.
- **Single-user & local** — no cloud dependencies, indexes stay on disk.

## Quick start

```bash
# 1. Clone and install
git clone https://github.com/yourusername/rag-system.git
cd rag-system
uv sync --extra dev

# 2. Index a project's docs
uv run rag index -p /path/to/your-project

# 3. Query
uv run rag query -p /path/to/your-project "how does authentication work?"
```

## Installation

Requires Python 3.10+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev
```

This installs the package in editable mode and exposes two console scripts:

- `rag` — CLI for indexing, querying, status, and purge.
- `rag-mcp` — MCP server for agent integration.

Alternatively, with pip:

```bash
pip install -e .
```

## Interfaces

### 1. CLI

```bash
# Index (defaults to current directory's docs/)
rag index

# Query
rag query "deployment steps"

# Status
rag status

# Purge
rag purge
```

For full CLI options see [`docs/usage.md`](docs/usage.md#cli).

### 2. HTTP API

Start the FastAPI server:

```bash
uv run uvicorn rag_system.server:app --host 127.0.0.1 --port 8000
```

Endpoints:

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/index` | Index a project's docs |
| `POST` | `/query` | Run a semantic query |
| `GET`  | `/status` | Check whether an index exists |
| `POST` | `/purge` | Delete a project's index |

Example:

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "how does authentication work?", "project_path": "/path/to/project", "top_k": 5}'
```

See [`docs/usage.md`](docs/usage.md#http-api) for more examples.

### 3. MCP Server

The `rag-mcp` command exposes four MCP tools:

- `index_docs`
- `query_docs`
- `docs_status`
- `purge_docs`

#### Hermes example

Add to `~/.hermes/config.yaml`:

```yaml
mcp_servers:
    rag:
        command: uv
        args:
            - run
            - --project
            - /path/to/rag-system
            - rag-mcp
```

Then restart Hermes. The tools will be prefixed, e.g. `mcp_rag_query_docs`.

See [`docs/usage.md`](docs/usage.md#mcp-setup-for-hermes) for details.

## Agent Skill

This repo includes an agent skill at [`skills/software-development/agentic-rag/SKILL.md`](skills/software-development/agentic-rag/SKILL.md). Point your agent at it, or install it with:

```bash
hermes skills install /path/to/rag-system/skills/software-development/agentic-rag/SKILL.md
```

## Configuration

| Variable | Purpose | Default |
|----------|---------|---------|
| `RAG_DATA_DIR` | Directory for persisted Chroma indexes and metadata | `~/.rag` |

Set it before indexing if you want indexes outside your home directory:

```bash
export RAG_DATA_DIR=/var/lib/rag-data
```

## Development

Run tests:

```bash
uv run pytest
```

Lint and format:

```bash
uv run ruff check src tests
uv run ruff format src tests
```

## How it works

1. **Chunk** markdown files by heading structure.
2. **Embed** chunks with `sentence-transformers/all-MiniLM-L6-v2`.
3. **Store** embeddings and metadata in ChromaDB.
4. **Retrieve** top-k nearest chunks for a query.
5. **Return** structured snippets with `file`, `section`, `content`, `score`, and `metadata`.

## Documentation

- [`docs/idea.md`](docs/idea.md) — design decisions
- [`docs/architecture.md`](docs/architecture.md) — architecture overview
- [`docs/plans/mvp-rag-system.md`](docs/plans/mvp-rag-system.md) — implementation plan
- [`docs/usage.md`](docs/usage.md) — detailed usage guide

## License

MIT
