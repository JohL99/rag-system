# Agentic RAG Usage Guide

The RAG system can be used from the command line, over HTTP, or as an MCP server for Hermes.

## CLI

The `rag` console script is installed by the package:

```bash
# Index markdown docs in ./docs (run from the project root)
rag index

# Query the index
rag query "how does authentication work?"

# Use an explicit project path
rag index -p /home/john/workspace/my-project
rag query -p /home/john/workspace/my-project "deployment steps"
```

Other commands:

```bash
rag status [-p <project>]
rag purge  [-p <project>]
```

Set `RAG_DATA_DIR` to control where indexes are persisted:

```bash
export RAG_DATA_DIR=/var/lib/rag-data
```

## HTTP API

Start the FastAPI server with `uvicorn`:

```bash
uv run --project /home/john/workspace/rag-system uvicorn rag_system.server:app --host 127.0.0.1 --port 8000
```

Endpoints:

- `POST /index` — index a project's docs
- `POST /query` — run a semantic query
- `GET /status` — check whether an index exists
- `POST /purge` — delete a project's index

Example with `curl`:

```bash
# Index
curl -X POST http://127.0.0.1:8000/index \
  -H "Content-Type: application/json" \
  -d '{"project_path": "/home/john/workspace/my-project", "docs_dir": "docs"}'

# Query
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "how does authentication work?", "project_path": "/home/john/workspace/my-project", "top_k": 5}'
```

## MCP Setup for Hermes

Add the RAG MCP server to `~/.hermes/config.yaml`:

```yaml
mcp_servers:
    rag:
        command: uv
        args:
            - run
            - --project
            - /home/john/workspace/rag-system
            - rag-mcp
```

Then restart Hermes. The MCP tools will be prefixed by the server name, e.g.:

- `mcp_rag_query_docs`
- `mcp_rag_index_docs`
- `mcp_rag_docs_status`
- `mcp_rag_purge_docs`

You can test that the server starts correctly manually:

```bash
timeout 5 uv run --project /home/john/workspace/rag-system rag-mcp
```

An exit code of `124` means the server stayed running for 5 seconds as expected.

## Environment Variables

- `RAG_DATA_DIR` — directory for persisted Chroma indexes and metadata.
