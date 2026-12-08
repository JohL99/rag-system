# Project Notes

## Idea

An agentic "brain" system that sits between a project's `docs/` directory and an AI agent. The agent queries the system with a natural-language question, and the system returns only the relevant excerpts from the markdown files, preserving the agent's context window.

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

## Open Design Questions

- Chunking strategy (heading-based vs. fixed-size vs. semantic).
- Context assembly (raw snippets vs. synthesized answer + citations vs. both).
- Index lifecycle (manual, file-watcher, git-hook, CI).
- Output format (markdown excerpts vs. structured JSON).
- Scope (markdown only at MVP, or include `.txt`, `.mdx`, code comments, etc.).
- Deployment model (single-user local tool vs. multi-user service).
