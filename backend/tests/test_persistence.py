"""Tests for Phase 8 SQLite persistence, session management, and feedback logging."""

import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.db.database import init_db
from backend.app.db.repository import DatabaseRepository, repository


@pytest.fixture
def temp_repo():
    """Create a temporary SQLite database repository fixture for isolated unit testing."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
        temp_db_path = Path(tf.name)

    init_db(temp_db_path)
    repo = DatabaseRepository(db_path=temp_db_path)
    yield repo

    # Cleanup temp file
    if temp_db_path.exists():
        try:
            os.remove(temp_db_path)
        except OSError:
            pass


def test_db_initialization_and_session_creation(temp_repo):
    """Verify that sessions can be created, listed, and retrieved."""
    # 1. Create a session
    sess = temp_repo.create_session(title="TCP Analysis Session")
    assert sess["session_id"].startswith("sess_")
    assert sess["title"] == "TCP Analysis Session"

    # 2. List sessions
    sessions = temp_repo.list_sessions()
    assert len(sessions) == 1
    assert sessions[0]["session_id"] == sess["session_id"]

    # 3. Get session
    retrieved = temp_repo.get_session(sess["session_id"])
    assert retrieved is not None
    assert retrieved["title"] == "TCP Analysis Session"
    assert retrieved["queries"] == []


def test_query_and_evidence_logging(temp_repo):
    """Verify that queries with retrieved evidence chunks are correctly persisted."""
    sess = temp_repo.create_session(title="ICMP Path Investigation")
    sid = sess["session_id"]

    # Log a RAG query
    chunks = [
        {
            "chunk_id": "icmp_t11_c1",
            "title": "RFC 792 - Time Exceeded",
            "source_reference": "RFC 792 Section 3.2",
            "similarity_score": 0.842,
            "content": "An ICMP Time Exceeded message is sent when the TTL reaches zero.",
        }
    ]

    qid = temp_repo.log_query(
        prompt="Why does traceroute use TTL?",
        response="Traceroute increments TTL so routers return ICMP Time Exceeded [Source 1].",
        mode="rag",
        model_name="SmolLM2-1.7B-Instruct",
        session_id=sid,
        has_sufficient_evidence=True,
        retrieval_latency_ms=18.5,
        generation_latency_ms=210.0,
        total_latency_ms=228.5,
        citations=["[Source 1]"],
        retrieved_chunks=chunks,
    )
    assert qid.startswith("qry_")

    # Retrieve session detail and verify cascade
    session_detail = temp_repo.get_session(sid)
    assert len(session_detail["queries"]) == 1
    logged_q = session_detail["queries"][0]
    assert logged_q["query_id"] == qid
    assert logged_q["mode"] == "rag"
    assert logged_q["has_sufficient_evidence"] is True
    assert len(logged_q["retrieved_chunks"]) == 1
    assert logged_q["retrieved_chunks"][0]["chunk_id"] == "icmp_t11_c1"
    assert logged_q["retrieved_chunks"][0]["similarity_score"] == 0.842


def test_user_feedback_recording(temp_repo):
    """Verify recording and querying faculty/user qualitative feedback."""
    qid = temp_repo.log_query(
        prompt="Explain TCP Fast Retransmit.",
        response="Fast Retransmit sends on 3 duplicate ACKs.",
        mode="rag",
        model_name="SmolLM2-1.7B-Instruct",
    )

    feedback = temp_repo.add_user_feedback(
        query_id=qid,
        rating=5,
        is_factual=True,
        notes="Accurate RFC 9293 specification alignment demonstrated.",
    )
    assert feedback["feedback_id"].startswith("fb_")
    assert feedback["rating"] == 5
    assert feedback["is_factual"] is True

    all_fb = temp_repo.list_feedbacks()
    assert len(all_fb) == 1
    assert all_fb[0]["feedback_id"] == feedback["feedback_id"]


def test_session_cascade_delete(temp_repo):
    """Verify deleting a session cascades to query logs and evidence logs."""
    sess = temp_repo.create_session(title="Session To Delete")
    sid = sess["session_id"]
    temp_repo.log_query(
        prompt="Test question",
        response="Test answer",
        mode="direct",
        model_name="SmolLM2",
        session_id=sid,
    )

    assert len(temp_repo.list_queries(session_id=sid)) == 1

    # Delete session
    deleted = temp_repo.delete_session(sid)
    assert deleted is True
    assert temp_repo.get_session(sid) is None
    assert len(temp_repo.list_queries(session_id=sid)) == 0


def test_api_history_endpoints():
    """Verify HTTP API contracts for /api/v1/history/ routes."""
    client = TestClient(app)

    # 1. Create session via API
    res = client.post("/api/v1/history/sessions", json={"title": "Viva Live Demo Session"})
    assert res.status_code == 201
    data = res.json()
    assert "session_id" in data
    session_id = data["session_id"]

    # 2. List sessions
    res = client.get("/api/v1/history/sessions")
    assert res.status_code == 200
    assert any(s["session_id"] == session_id for s in res.json())

    # 3. Retrieve session detail
    res = client.get(f"/api/v1/history/sessions/{session_id}")
    assert res.status_code == 200
    assert res.json()["title"] == "Viva Live Demo Session"

    # 4. List queries
    res = client.get("/api/v1/history/queries")
    assert res.status_code == 200
    assert isinstance(res.json(), list)

    # 5. Clean up session
    del_res = client.delete(f"/api/v1/history/sessions/{session_id}")
    assert del_res.status_code == 200
