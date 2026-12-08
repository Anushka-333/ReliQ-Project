"""Tests for LLM generation schemas, endpoints, and inference service."""

from unittest.mock import patch
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.core.config import settings

client = TestClient(app)


def test_model_status_endpoint():
    """Verify that /api/v1/model-status returns current state and memory info."""
    response = client.get(f"{settings.API_V1_STR}/model-status")
    assert response.status_code == 200
    data = response.json()
    assert "model_name" in data
    assert "is_loaded" in data
    assert "device" in data
    assert "memory_used_mb" in data
    assert data["device"] == settings.MODEL_DEVICE


def test_generate_endpoint_validation_errors():
    """Verify that invalid payloads (empty prompt, invalid temp) fail with HTTP 422."""
    # Test empty prompt
    response = client.post(
        f"{settings.API_V1_STR}/generate",
        json={"prompt": ""},
    )
    assert response.status_code == 422

    # Test invalid temperature (> 2.0)
    response = client.post(
        f"{settings.API_V1_STR}/generate",
        json={
            "prompt": "What is TCP?",
            "temperature": 5.0,
        },
    )
    assert response.status_code == 422


def test_generate_endpoint_with_mocked_llm():
    """Verify that /api/v1/generate correctly serializes generation responses."""
    mock_answer = "TCP provides reliable, ordered, and error-checked delivery of a stream of octets."
    mock_latency = 312.4
    mock_tokens = 24

    with patch("backend.app.routes.llm.llm_service.generate") as mock_generate:
        mock_generate.return_value = (mock_answer, mock_latency, mock_tokens)

        response = client.post(
            f"{settings.API_V1_STR}/generate",
            json={
                "prompt": "Explain what TCP is in computer networks.",
                "max_new_tokens": 100,
                "temperature": 0.1,
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["query"] == "Explain what TCP is in computer networks."
        assert data["answer"] == mock_answer
        assert data["latency_ms"] == mock_latency
        assert data["tokens_generated"] == mock_tokens
        assert "timestamp" in data
