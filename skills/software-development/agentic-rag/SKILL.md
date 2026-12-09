---
name: agentic-rag
description: Use when indexing and querying a project's markdown documentation for an AI agent. Covers CLI, HTTP API, and MCP setup.
version: 1.0.0
author: Hermes Agent
license: MIT
metadata:
  hermes:
    tags: [rag, documentation, retrieval, mcp, markdown]
    related_skills: []
---

# Agentic RAG System

A local, single-user retrieval tool that indexes a project's markdown documentation and returns the most relevant excerpts to an agent. It is useful when a project has docs in a `docs/` directory and you want an agent to answer questions without reading every file.

## When to Use

- A project has markdown docs you want an agent to query.
- You need semantic search over documentation, READMEs, or handover notes.
- You want to expose indexing and querying via CLI, HTTP, or MCP.

Do not use for:
- Real-time web search.
- General knowledge questions unrelated to the indexed project.
- Multi-user production deployments without auth.

## What You Get

- `rag index` — index a project's docs.
- `rag query` — return relevant snippets.
- `rag status` — check whether an index exists and how many files/chunks it has.
- `rag purge` — delete a project's index.
- HTTP API on FastAPI.
- MCP server for agents that support the Model Context Protocol.

## Installation

Clone or copy the repository, then install with `uv`:

```bash
cd /path/to/rag-system
uv sync --extra dev
```

Or install in editable mode with pip:

```bash
cd /path/to/rag-system
pip install -e .
```

This exposes the console scripts `rag` and `rag-mcp`.

## Environment Variables

| Variable | Purpose | Default |
|----------|---------|---------|
| `RAG_DATA_DIR` | Directory for persisted Chroma indexes and metadata | `~/.rag` |

Set it before indexing if you want indexes outside your home directory:

```bash
export RAG_DATA_DIR=/var/lib/rag-data
```

## CLI Usage

### Index

From the project root:

```bash
cd /path/to/project
rag index
```

With an explicit project path:

```bash
rag index -p /path/to/project
```

Output is JSON with `files_seen`, `files_indexed`, `chunks_created`, `up_to_date`, `duration_ms`, and `errors`.

- `files_seen` = total markdown files found.
- `files_indexed` = files that were actually embedded (new or changed).
- `chunks_created` = new chunks embedded.
- `up_to_date` = true when files were seen but none needed re-indexing.

If `files_seen` is 0, there were no matching markdown files. If `files_seen` is positive and `files_indexed` is 0, the index is already current.

### Query

```bash
rag query "how does authentication work?"
```

JSON output:

```bash
rag query "deployment steps" --format json
```

Result shape:

```json
{
  "query": "...",
  "results": [
    {
      "file": "docs/components/broker-service.md",
      "section": ["### 7.1 Home Server Registration"],
      "content": "...",
      "score": 0.756,
      "metadata": {}
    }
  ]
}
```

### Status

```bash
rag status
```

Output:

```json
{
  "project": "/path/to/project",
  "indexed": true,
  "file_count": 7,
  "chunk_count": 215,
  "last_indexed_at": null
}
```

### Purge

```bash
rag purge
```

Confirms before deleting the project index.

## HTTP API Usage

Start the server:

```bash
cd /path/to/project
uv run --project /path/to/rag-system uvicorn rag_system.server:app --host 127.0.0.1 --port 8000
```

Endpoints:

- `POST /index`
- `POST /query`
- `GET /status`
- `POST /purge`

Index example:

```bash
curl -X POST http://127.0.0.1:8000/index \
  -H "Content-Type: application/json" \
  -d '{"project_path": "/path/to/project", "docs_dir": "docs"}'
```

Query example:

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "how does authentication work?", "project_path": "/path/to/project", "top_k": 5}'
```

## MCP Server Setup

The package includes an MCP server entry point named `rag-mcp`. It exposes these tools:

- `index_docs(project_path, docs_dir, ...)`
- `query_docs(query, project_path, top_k, ...)`
- `docs_status(project_path)`
- `purge_docs(project_path)`

### Hermes Example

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

Restart the agent session. Tools will be prefixed with the server name, e.g. `mcp_rag_query_docs`.

### Other MCP Clients

Point your MCP client at the `rag-mcp` command:

```bash
uv run --project /path/to/rag-system rag-mcp
```

The server speaks stdio MCP and uses `RAG_DATA_DIR` from its environment.

## Agent Integration Patterns

### When to Index

- Index after cloning a project, before asking questions.
- Re-index after docs change. The indexer is incremental; unchanged files are skipped.
- If `up_to_date` is `true`, the existing index is current.

### When to Query

- Use `rag query` or `query_docs` when the user asks a question that requires project-specific context.
- Include the top 3–5 snippets in the agent's working context.

### Interpreting Results

- `score` is cosine similarity distance (lower is better for cosine distance; higher raw value here means more similar in the model's embedding space).
- `section` contains the heading path, if any.
- `file` is relative to `project_path`.

## Common Pitfalls

1. **Forgetting the project path.** If `project_path` is omitted, the current working directory is used. In an agent context, CWD may not be the project you expect. Always pass `project_path` explicitly.

2. **Querying before indexing.** `rag query` on an unindexed project returns empty results. Check `rag status` first or run `rag index`.

3. **First index is slow.** The first run downloads the sentence-transformer embedding model. Subsequent runs reuse the cached model.

4. **Using different `RAG_DATA_DIR` values.** CLI, HTTP server, and MCP server must use the same `RAG_DATA_DIR` to see the same indexes. Set it explicitly and consistently.

5. **Expecting code comments to be indexed.** The default indexer only collects `**/*.md` files under `docs/` and `README.md` at the project root. Adjust `include`/`docs_dir` if you need other file types.

## Verification Checklist

- [ ] Repository is cloned and dependencies installed (`uv sync --extra dev` or `pip install -e .`).
- [ ] `RAG_DATA_DIR` is set consistently across CLI/HTTP/MCP if not using the default.
- [ ] `rag index -p /path/to/project` returns `files_seen` > 0.
- [ ] `rag status -p /path/to/project` returns `indexed: true` with matching `file_count` and `chunk_count`.
- [ ] `rag query -p /path/to/project "..."` returns relevant snippets.
- [ ] HTTP server responds to `POST /query` with results.
- [ ] MCP client discovers `index_docs`, `query_docs`, `docs_status`, `purge_docs`.
