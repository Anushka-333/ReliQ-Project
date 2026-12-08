"""Tests for RAG pipeline: vector search, evidence retrieval, citation tracking, and API endpoints."""

from unittest.mock import patch
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.core.config import settings
from backend.app.services.rag_service import rag_service

client = TestClient(app)


def test_rag_index_status_endpoint():
    """Verify that /api/v1/rag/index-status returns valid index state and 47 indexed vectors."""
    response = client.get(f"{settings.API_V1_STR}/rag/index-status")
    assert response.status_code == 200
    data = response.json()
    assert data["is_indexed"] is True
    assert data["total_vectors"] == 47
    assert "index.faiss" in data["index_path"]


def test_rag_semantic_retrieval_accuracy():
    """Verify that semantic retrieval returns relevant RFC chunks for domain questions."""
    # Query about TCP handshake
    chunks, latency_ms = rag_service.retrieve("How does the TCP three-way handshake establish a connection?", top_k=3)
    assert len(chunks) > 0
    assert latency_ms > 0
    # Top chunk should be from TCP RFC
    top_chunk = chunks[0]
    assert "tcp" in top_chunk.chunk_id.lower() or "tcp" in top_chunk.title.lower()
    assert top_chunk.similarity_score > 0.40
    assert top_chunk.source_reference == "RFC 9293"

    # Query about UDP header
    udp_chunks, _ = rag_service.retrieve("What is the length of the UDP header and what are its fields?", top_k=2)
    assert len(udp_chunks) > 0
    assert "udp" in udp_chunks[0].chunk_id.lower()
    assert udp_chunks[0].source_reference == "RFC 768"


def test_rag_out_of_domain_insufficient_evidence():
    """Verify that queries unrelated to Computer Networks fail similarity threshold and return insufficient evidence."""
    response = client.post(
        f"{settings.API_V1_STR}/rag/query",
        json={
            "prompt": "How do you make a strawberry cheesecake at home?",
            "similarity_threshold": 0.45,
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["has_sufficient_evidence"] is False
    assert "Insufficient evidence" in data["answer"]
    assert len(data["retrieved_chunks"]) == 0
    assert len(data["citations"]) == 0


def test_rag_query_endpoint_with_mocked_llm():
    """Verify end-to-end /api/v1/rag/query returns citation-grounded response and timing metrics."""
    mock_answer = (
        "According to [Source 1] (RFC 9293), the TCP three-way handshake synchronizes Initial Sequence "
        "Numbers (ISNs) using SYN, SYN-ACK, and ACK segments."
    )
    mock_gen_latency = 240.5
    mock_tokens = 32

    with patch("backend.app.services.rag_service.llm_service.generate") as mock_generate:
        mock_generate.return_value = (mock_answer, mock_gen_latency, mock_tokens)

        response = client.post(
            f"{settings.API_V1_STR}/rag/query",
            json={
                "prompt": "Explain the TCP three-way handshake.",
                "top_k": 3,
                "similarity_threshold": 0.30,
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["has_sufficient_evidence"] is True
        assert data["answer"] == mock_answer
        assert len(data["retrieved_chunks"]) > 0
        assert "RFC 9293" in data["citations"]
        assert data["retrieval_latency_ms"] > 0
        assert data["generation_latency_ms"] == mock_gen_latency
        assert data["total_latency_ms"] >= mock_gen_latency
