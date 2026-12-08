"""Pydantic schemas for chat sessions, historical queries, and user feedback."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class SessionCreateRequest(BaseModel):
    """Payload to initiate a new chat session."""

    title: str = Field(..., min_length=1, max_length=120, description="Session topic or title")
    session_id: Optional[str] = Field(None, description="Optional custom session identifier")


class SessionResponse(BaseModel):
    """Session summary model."""

    session_id: str
    title: str
    created_at: str
    updated_at: str


class EvidenceLogItem(BaseModel):
    """Single evidence chunk recorded in DB."""

    chunk_id: str
    title: str
    source_reference: str
    similarity_score: float
    content_snippet: str


class QueryLogResponse(BaseModel):
    """Detailed query log item."""

    query_id: str
    session_id: Optional[str] = None
    prompt: str
    response: str
    mode: str
    model_name: str
    has_sufficient_evidence: bool
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    citations: List[str] = []
    created_at: str
    retrieved_chunks: Optional[List[EvidenceLogItem]] = None


class SessionDetailResponse(SessionResponse):
    """Session model including chronological conversation queries."""

    queries: List[QueryLogResponse] = []


class UserFeedbackRequest(BaseModel):
    """Payload to record evaluation feedback on an inference response."""

    query_id: str = Field(..., description="ID of the query being rated")
    rating: int = Field(..., ge=1, le=5, description="1 to 5 quality rating")
    is_factual: bool = Field(True, description="True if output was factually correct")
    notes: Optional[str] = Field("", description="Optional notes or observations")


class UserFeedbackResponse(BaseModel):
    """Confirmation response for recorded feedback."""

    feedback_id: str
    query_id: str
    rating: int
    is_factual: bool
    notes: str
    created_at: str
