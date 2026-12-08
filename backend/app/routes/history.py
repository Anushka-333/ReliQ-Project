"""API endpoints for session history, query audit logging, and faculty feedback."""

from typing import List, Optional
from fastapi import APIRouter, HTTPException, Query, status

from backend.app.db.repository import repository
from backend.app.schemas.history import (
    SessionCreateRequest,
    SessionResponse,
    SessionDetailResponse,
    QueryLogResponse,
    UserFeedbackRequest,
    UserFeedbackResponse,
)

router = APIRouter(prefix="/history", tags=["Persistence & Audit Logging"])


@router.post(
    "/sessions",
    response_model=SessionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new conversation session",
)
async def create_session(request: SessionCreateRequest) -> SessionResponse:
    """Create a new conversational session in the database."""
    session = repository.create_session(title=request.title, session_id=request.session_id)
    return SessionResponse(**session)


@router.get(
    "/sessions",
    response_model=List[SessionResponse],
    summary="List past chat sessions",
)
async def list_sessions(
    limit: int = Query(default=20, ge=1, le=100)
) -> List[SessionResponse]:
    """Retrieve all conversation sessions ordered by latest activity."""
    sessions = repository.list_sessions(limit=limit)
    return [SessionResponse(**s) for s in sessions]


@router.get(
    "/sessions/{session_id}",
    response_model=SessionDetailResponse,
    summary="Get session conversation history and retrieved evidence",
)
async def get_session(session_id: str) -> SessionDetailResponse:
    """Retrieve full conversation queries and evidence logs for a given session ID."""
    session = repository.get_session(session_id)
    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session '{session_id}' not found.",
        )
    return SessionDetailResponse(**session)


@router.delete(
    "/sessions/{session_id}",
    summary="Delete a chat session",
)
async def delete_session(session_id: str):
    """Delete a session and all its associated query logs and evidence."""
    success = repository.delete_session(session_id)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session '{session_id}' not found.",
        )
    return {"status": "success", "message": f"Session '{session_id}' deleted."}


@router.get(
    "/queries",
    response_model=List[QueryLogResponse],
    summary="List recent query logs",
)
async def list_queries(
    limit: int = Query(default=30, ge=1, le=100),
    session_id: Optional[str] = None,
) -> List[QueryLogResponse]:
    """Retrieve audit log of recent question answering interactions."""
    queries = repository.list_queries(limit=limit, session_id=session_id)
    return [QueryLogResponse(**q) for q in queries]


@router.post(
    "/feedback",
    response_model=UserFeedbackResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Submit evaluation feedback for an answer",
)
async def record_feedback(request: UserFeedbackRequest) -> UserFeedbackResponse:
    """Record quality score and hallucination rating for viva/faculty demonstrations."""
    feedback = repository.add_user_feedback(
        query_id=request.query_id,
        rating=request.rating,
        is_factual=request.is_factual,
        notes=request.notes or "",
    )
    return UserFeedbackResponse(**feedback)


@router.get(
    "/feedbacks",
    response_model=List[UserFeedbackResponse],
    summary="List evaluation feedbacks",
)
async def list_feedbacks(
    limit: int = Query(default=50, ge=1, le=100)
) -> List[UserFeedbackResponse]:
    """List recent faculty/user evaluations."""
    feedbacks = repository.list_feedbacks(limit=limit)
    return [UserFeedbackResponse(**f) for f in feedbacks]
