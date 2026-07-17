from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(..., min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=8, ge=1, le=15)
    history: list[ChatMessage] = Field(default_factory=list)


class SourceInfo(BaseModel):
    source_file: str
    page: int | str | None = None
    similarity_score: float
    excerpt: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceInfo]


class HealthResponse(BaseModel):
    status: str
    vector_store_count: int
    groq_configured: bool


class IngestResponse(BaseModel):
    status: str
    message: str
    documents_loaded: int = 0
    chunks_stored: int = 0
    vector_store_count: int = 0
