"""Pydantic request/response schemas for the chat API."""

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    session_id: str | None = None


class Citation(BaseModel):
    file_id: str = ""
    filename: str | None = None
    quote: str | None = None
    score: float | None = None


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)


class RetrievedChunk(BaseModel):
    content: str = ""
    document_name: str | None = None
    score: float | None = None
