from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=2)
    top_k: int = Field(4, ge=1, le=20)


class SourceChunk(BaseModel):
    source: str
    chunk_id: int
    score: float
    text: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]


class IngestResponse(BaseModel):
    files_processed: int
    chunks_indexed: int
    vector_db: str
