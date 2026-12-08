"""Unit and integration tests for ReliQ Evaluation Metrics and Benchmarking API."""

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.core.config import settings
from evaluation.metrics import (
    compute_token_overlap,
    compute_groundedness_score,
    verify_citations,
)

client = TestClient(app)


def test_token_overlap_computation():
    """Verify precision, recall, and F1 calculations against reference."""
    # Exact match
    res_exact = compute_token_overlap("TCP provides reliable byte stream delivery", "TCP provides reliable byte stream delivery")
    assert res_exact["f1"] == 1.0
    assert res_exact["precision"] == 1.0
    assert res_exact["recall"] == 1.0

    # Disjoint text
    res_disjoint = compute_token_overlap("Apples and oranges", "TCP and UDP protocols")
    assert res_disjoint["f1"] < 0.4  # only 'and' matches

    # Empty text
    res_empty = compute_token_overlap("", "some reference")
    assert res_empty["f1"] == 0.0


def test_groundedness_scoring():
    """Verify groundedness ratio measures content word presence in context."""
    context = [
        "The standard TCP header is 20 bytes long. It includes Source Port, Destination Port, and Sequence Number."
    ]
    # Fully grounded prediction
    pred_grounded = "The standard TCP header is 20 bytes long with Sequence Number."
    score_high = compute_groundedness_score(pred_grounded, context)
    assert score_high >= 0.80

    # Ungrounded hallucination
    pred_hallucination = "Quantum entanglement enables instantaneous teleportation across parallel dimensions."
    score_low = compute_groundedness_score(pred_hallucination, context)
    assert score_low == 0.0


def test_citation_verification():
    """Verify that valid citations are confirmed and out-of-bounds citations flagged."""
    retrieved_chunks = [
        {"chunk_id": "rfc9293_tcp_c001", "source_reference": "RFC 9293"},
        {"chunk_id": "rfc768_udp_c001", "source_reference": "RFC 768"},
    ]

    # Valid citation [Source 1] and [Source 2]
    text_valid = "According to [Source 1] (RFC 9293) and [Source 2], the protocols differ."
    res_valid = verify_citations(text_valid, retrieved_chunks)
    assert res_valid["has_citations"] is True
    assert res_valid["valid_citations"] >= 2
    assert res_valid["hallucinated_citations"] == 0
    assert res_valid["citation_precision"] == 1.0

    # Hallucinated citation [Source 9] (only 2 chunks exist)
    text_invalid = "According to [Source 9], TCP was invented yesterday."
    res_invalid = verify_citations(text_invalid, retrieved_chunks)
    assert res_invalid["hallucinated_citations"] == 1
    assert res_invalid["citation_precision"] == 0.0


def test_evaluation_results_endpoint():
    """Verify GET /api/v1/evaluation/results returns 4-configuration benchmark data."""
    response = client.get(f"{settings.API_V1_STR}/evaluation/results")
    assert response.status_code == 200
    data = response.json()
    assert data["benchmark_name"] == "ReliQ 4-Configuration Reliability Benchmark"
    assert "configurations_summary" in data
    assert len(data["configurations_summary"]) == 4

    config_ids = [c["config_id"] for c in data["configurations_summary"]]
    assert "config_1_base" in config_ids
    assert "config_2_lora" in config_ids
    assert "config_3_base_rag" in config_ids
    assert "config_4_lora_rag" in config_ids
