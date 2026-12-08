# Agentic RAG System

A single-user local RAG tool that indexes a project's markdown documentation and returns relevant snippets to AI agents. It sits between a project's `docs/` directory and an agent, preserving the agent's context window by returning only the most relevant excerpts.

## Quick links

- **Design decisions:** [`docs/idea.md`](docs/idea.md)
- **Architecture:** [`docs/architecture.md`](docs/architecture.md)
- **Implementation plan:** [`docs/plans/mvp-rag-system.md`](docs/plans/mvp-rag-system.md)

## Current status

📝 Design complete. Implementation pending.

## Development setup

This project uses `uv` for dependency management.

```bash
uv sync --extra dev
```

Run tests:

```bash
pytest
```

## Interfaces

The system exposes three interfaces to consumers:

1. **MCP server** (primary) — `rag-mcp`
2. **HTTP API** (secondary) — `rag-server`
3. **CLI** (convenience) — `rag query`, `rag index`, `rag status`, `rag purge`

See [`docs/plans/mvp-rag-system.md`](docs/plans/mvp-rag-system.md) for exact command and endpoint details.

## License

MIT
