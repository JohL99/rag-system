# Agentic RAG System Architecture

## Overview

The Agentic RAG System is a single-user local tool that indexes a project's markdown documentation and returns relevant snippets to AI agents. It preserves the agent's context window by acting as a retrieval layer between the project's `docs/` directory and the agent.

## Design Principles

- **Retriever only:** The system never calls a separate LLM for synthesis. The consuming agent performs all reasoning.
- **Multi-interface:** MCP is the primary transport, HTTP is secondary, and CLI is for scripts and human convenience.
- **Local-first:** Runs on the developer's machine with offline embeddings by default.
- **Project-isolated:** Each project gets its own index keyed by a hash of its canonical path.
- **Clean errors:** All consumer-facing errors are typed JSON objects. Stack traces stay server-side.

## Component Boundaries

```mermaid
flowchart TB
    subgraph Consumers
        Agent["AI Agent / Hermes"]
        Browser["Browser / curl"]
        Terminal["Terminal / CI"]
    end

    subgraph Interfaces
        MCP["MCP Server\nstdio"]
        HTTP["FastAPI HTTP Server"]
        CLI["Click CLI"]
    end

    subgraph Core
        Router["Request Router\nvalidates, dispatches"]
        Indexer["Indexer\nwalk, chunk, hash, embed"]
        Retriever["Retriever\nsemantic search"]
        Config["Project Config + Key Derivation"]
    end

    subgraph Storage
        Chromadb[(ChromaDB\nper-project collection)]
        Hashes["hashes.json\nincremental state"]
        RagConfig["config.yaml\nper-project settings"]
    end

    subgraph External
        Embeddings["Embedding Backend\nsentence-transformers (default)\nOllama / OpenAI (optional)"]
    end

    Agent -->|query_docs / index_docs| MCP
    Browser -->|POST /query /index| HTTP
    Terminal -->|rag query / index| CLI

    MCP --> Router
    HTTP --> Router
    CLI --> Router

    Router --> Config
    Config -->|project_key| Chromadb
    Config -->|project_path| Indexer
    Config -->|project_path| Retriever

    Router -->|index_docs| Indexer
    Router -->|query_docs| Retriever

    Indexer -->|chunks + metadata| Chromadb
    Indexer -->|file hashes| Hashes
    Indexer -->|read| RagConfig

    Retriever -->|query embedding| Embeddings
    Retriever -->|top-k results| Chromadb

    Indexer -->|embed chunks| Embeddings
```

## Data Flow

### Indexing flow

```mermaid
sequenceDiagram
    autonumber
    participant CLI as CLI / MCP / HTTP
    participant Router as Request Router
    participant Config as Config + Key Derivation
    participant Indexer as Indexer
    participant Embeddings as Embedding Backend
    participant Chroma as ChromaDB
    participant Hashes as hashes.json

    CLI->>Router: index_docs(project_path, docs_dir, ...)
    Router->>Config: resolve project root + key
    Config-->>Router: project_key, data_dir
    Router->>Indexer: index project
    Indexer->>Indexer: walk files with include/exclude globs
    Indexer->>Indexer: compute content hashes
    Indexer->>Hashes: compare with stored hashes
    Indexer->>Indexer: parse frontmatter + chunk by headings
    Indexer->>Embeddings: embed new/changed chunks
    Embeddings-->>Indexer: vectors
    Indexer->>Chroma: upsert chunks + metadata
    Indexer->>Hashes: write updated hashes
    Indexer-->>Router: status {files, chunks, duration, errors}
    Router-->>CLI: typed JSON response
```
---

### Query flow

```mermaid
sequenceDiagram
    autonumber
    participant CLI as CLI / MCP / HTTP
    participant Router as Request Router
    participant Config as Config + Key Derivation
    participant Retriever as Retriever
    participant Embeddings as Embedding Backend
    participant Chroma as ChromaDB

    CLI->>Router: query_docs(query, project_path, top_k, ...)
    Router->>Config: resolve project root + key
    Config-->>Router: project_key, data_dir
    Router->>Retriever: query project
    Retriever->>Chroma: check index exists
    alt no index
        Chroma-->>Retriever: empty
        Retriever-->>Router: error index_not_found
    else index exists
        Retriever->>Embeddings: embed query
        Embeddings-->>Retriever: query vector
        Retriever->>Chroma: similarity search (top_k)
        Chroma-->>Retriever: top-k chunks + metadata + distances
        Retriever->>Retriever: format to typed result list
        Retriever-->>Router: results
    end
    Router-->>CLI: typed JSON response
```

## Module Structure

```text
src/rag_system/
├── __init__.py
├── cli.py              # Click CLI: query, index, status, purge
├── server.py           # FastAPI HTTP server
├── mcp_server.py       # stdio MCP server + tool definitions
├── router.py           # Shared validation and dispatch logic
├── indexer.py          # File walking, chunking, hashing, embedding
├── retriever.py        # Semantic search and result formatting
├── chunker.py          # Markdown heading-aware chunking
├── config.py           # Project resolution, key derivation, paths
├── embeddings.py       # Backend abstraction (sentence-transformers, Ollama, OpenAI)
├── models.py           # Pydantic request/response/error models
├── exceptions.py       # Typed error classes
└── logging_config.py   # Server-side logging
```

## Storage Layout

```text
~/.rag/
├── config.yaml              # global defaults (optional)
└── projects/
    └── {project_key}/
        ├── chromadb/        # ChromaDB persistent store
        ├── hashes.json      # incremental content hashes
        └── config.yaml      # per-project overrides
```

## Request/Response Models

See `docs/idea.md` for the locked-in output format and error taxonomy. All interfaces (CLI, HTTP, MCP) share the same core parameters and return the same structured shapes.

## Status

📝 Draft — pending implementation.
