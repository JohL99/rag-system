from pydantic import BaseModel, Field, computed_field


class QueryRequest(BaseModel):
    project_path: str | None = None
    query: str = Field(..., min_length=1, max_length=4096)
    top_k: int = Field(default=5, ge=1, le=20)
    docs_dir: str = "docs"
    include: str | None = "**/*.md"
    exclude: str | None = None
    max_chunk_size: int = Field(default=1024, ge=128)


class Snippet(BaseModel):
    file: str
    section: list[str]
    content: str
    score: float
    metadata: dict = Field(default_factory=dict)


class QueryResponse(BaseModel):
    query: str
    project: str
    count: int
    results: list[Snippet]


class IndexRequest(BaseModel):
    project_path: str | None = None
    docs_dir: str = "docs"
    include: str | None = "**/*.md"
    exclude: str | None = None
    max_chunk_size: int = Field(default=1024, ge=128)


class IndexStatus(BaseModel):
    project: str
    indexed: bool
    file_count: int = 0
    chunk_count: int = 0
    last_indexed_at: str | None = None


class IndexResult(BaseModel):
    project: str
    files_indexed: int
    chunks_created: int
    duration_ms: int
    errors: list[str] = Field(default_factory=list)
    files_seen: int = 0

    @computed_field
    @property
    def up_to_date(self) -> bool:
        return (
            self.files_seen > 0
            and self.files_indexed == 0
            and self.chunks_created == 0
            and not self.errors
        )


class ErrorDetail(BaseModel):
    type: str
    message: str


class ErrorResponse(BaseModel):
    success: bool = False
    error: ErrorDetail


class PurgeResult(BaseModel):
    success: bool = True
    project: str
    purged: bool
