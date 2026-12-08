"""Unit and integration tests for root and health check endpoints."""

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.core.config import settings

client = TestClient(app)


def test_root_endpoint():
    """Verify that root endpoint responds with status 200 and valid metadata."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "operational"
    assert data["service"] == settings.APP_NAME
    assert data["version"] == settings.APP_VERSION
    assert "documentation" in data


def test_health_endpoint():
    """Verify that /api/v1/health returns status 'ok' and application info."""
    response = client.get(f"{settings.API_V1_STR}/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["app_name"] == settings.APP_NAME
    assert data["version"] == settings.APP_VERSION
    assert "timestamp" in data


def test_system_info_endpoint():
    """Verify that /api/v1/system-info returns hardware statistics."""
    response = client.get(f"{settings.API_V1_STR}/system-info")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "platform" in data
    assert "python_version" in data
    assert "cpu" in data
    assert "memory" in data
    assert data["memory"]["total_gb"] > 0
    assert data["cpu"]["cpu_count_logical"] > 0
    assert data["target_model"] == settings.BASE_MODEL_NAME
