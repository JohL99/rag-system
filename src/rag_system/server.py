"""FastAPI HTTP server for the Agentic RAG system."""

import os

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from rag_system.exceptions import RagSystemError
from rag_system.models import IndexRequest, QueryRequest
from rag_system.router import RagRouter

app = FastAPI(title="Agentic RAG System")
router = RagRouter()


def _data_dir() -> str | None:
    """Return the configured RAG data directory, if any."""
    return os.environ.get("RAG_DATA_DIR")


@app.exception_handler(RagSystemError)
def handle_rag_error(request: Request, exc: RagSystemError) -> JSONResponse:
    return JSONResponse(status_code=400, content=exc.to_dict())


@app.post("/query")
def query(request: QueryRequest):
    return router.query(request, data_dir=_data_dir())


@app.post("/index")
def index(request: IndexRequest):
    return router.index(request, data_dir=_data_dir())


@app.get("/status")
def status(project_path: str | None = None):
    return router.status(project_path, data_dir=_data_dir())


@app.post("/purge")
def purge(project_path: str | None = None):
    return router.purge(project_path, data_dir=_data_dir())
