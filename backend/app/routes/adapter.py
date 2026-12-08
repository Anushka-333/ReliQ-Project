"""API endpoints for managing and toggling domain-adapted LoRA model weights."""

from fastapi import APIRouter, HTTPException, status
from backend.app.schemas.adapter import (
    LoadAdapterRequest,
    AdapterStatusResponse,
)
from backend.app.services.llm_service import llm_service

router = APIRouter(prefix="/adapter", tags=["Domain Adaptation (LoRA)"])


@router.get(
    "/status",
    response_model=AdapterStatusResponse,
    summary="Get active adapter status",
    description="Reports whether a fine-tuned LoRA adapter is currently active on top of the base model.",
)
async def get_adapter_status() -> AdapterStatusResponse:
    """Return whether a domain-specific LoRA adapter is attached to the model."""
    is_active = llm_service.active_adapter_name is not None
    return AdapterStatusResponse(
        is_adapter_active=is_active,
        adapter_name=llm_service.active_adapter_name,
        adapter_path=llm_service.active_adapter_path,
        base_model_name=llm_service.model_name,
        device=llm_service.device,
    )


@router.post(
    "/load",
    response_model=AdapterStatusResponse,
    summary="Attach a trained LoRA adapter",
    description="Loads trained LoRA weights onto the active base model for domain adaptation.",
)
async def load_adapter(request: LoadAdapterRequest) -> AdapterStatusResponse:
    """Load and activate a LoRA adapter."""
    try:
        llm_service.load_adapter(
            adapter_path=request.adapter_path,
            adapter_name=request.adapter_name,
        )
        return await get_adapter_status()
    except FileNotFoundError as fnf:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(fnf),
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load LoRA adapter: {str(e)}",
        )


@router.post(
    "/unload",
    response_model=AdapterStatusResponse,
    summary="Detach active LoRA adapter",
    description="Reverts the model to the pure baseline model without domain adapter weights.",
)
async def unload_adapter() -> AdapterStatusResponse:
    """Detach any active LoRA adapter and restore the base model."""
    try:
        llm_service.unload_adapter()
        return await get_adapter_status()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to unload LoRA adapter: {str(e)}",
        )
