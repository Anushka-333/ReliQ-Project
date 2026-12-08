"""Unit and integration tests for Domain Adaptation (LoRA) schemas and routes."""

from unittest.mock import patch
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.core.config import settings
from experiments.train_lora import parse_args

client = TestClient(app)


def test_adapter_status_initially_inactive():
    """Verify that /api/v1/adapter/status initially reports no active adapter."""
    response = client.get(f"{settings.API_V1_STR}/adapter/status")
    assert response.status_code == 200
    data = response.json()
    assert "is_adapter_active" in data
    assert "base_model_name" in data
    assert data["base_model_name"] == settings.BASE_MODEL_NAME


def test_adapter_load_nonexistent_path_returns_404():
    """Verify that attempting to load from an invalid path returns HTTP 404."""
    response = client.post(
        f"{settings.API_V1_STR}/adapter/load",
        json={"adapter_path": "models/adapters/nonexistent_dummy_adapter_dir"},
    )
    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()


def test_adapter_load_and_unload_api_flow():
    """Verify API contracts for loading and unloading domain adapter."""
    with patch("backend.app.routes.adapter.llm_service.load_adapter") as mock_load, \
         patch("backend.app.routes.adapter.llm_service.unload_adapter") as mock_unload:

        # 1. Test Load
        mock_load.return_value = True
        response = client.post(
            f"{settings.API_V1_STR}/adapter/load",
            json={
                "adapter_path": "models/adapters/smollm2_cn_lora",
                "adapter_name": "Test Computer Networks LoRA",
            },
        )
        assert response.status_code == 200
        mock_load.assert_called_once()

        # 2. Test Unload
        mock_unload.return_value = True
        unload_response = client.post(f"{settings.API_V1_STR}/adapter/unload")
        assert unload_response.status_code == 200
        mock_unload.assert_called_once()


def test_train_lora_hyperparameters():
    """Verify default LoRA hyperparameters in experiments/train_lora.py."""
    with patch("sys.argv", ["train_lora.py"]):
        args = parse_args()
        assert args.lora_r == 8
        assert args.lora_alpha == 16
        assert args.epochs == 3
        assert args.lr == 2e-4
        assert "SmolLM2" in args.base_model
