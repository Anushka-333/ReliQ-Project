"""API endpoints for SLM generation, inference, and model management."""

from fastapi import APIRouter, HTTPException, status
from backend.app.db.repository import repository
from backend.app.schemas.llm import (
    GenerateRequest,
    GenerateResponse,
    ModelStatusResponse,
)
from backend.app.services.llm_service import llm_service

router = APIRouter(prefix="", tags=["SLM Inference & Generation"])


@router.post(
    "/generate",
    response_model=GenerateResponse,
    summary="Generate answer using baseline SLM",
    description="Processes a domain question using SmolLM2 baseline without external context/RAG.",
)
async def generate_answer(request: GenerateRequest) -> GenerateResponse:
    """Generate answer from user prompt using the loaded baseline Small Language Model."""
    try:
        answer, latency_ms, tokens_generated = llm_service.generate(
            prompt=request.prompt,
            system_prompt=request.system_prompt,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
        )

        # Audit log into SQLite database
        try:
            repository.log_query(
                prompt=request.prompt,
                response=answer,
                mode="direct",
                model_name=llm_service.model_name,
                has_sufficient_evidence=True,
                generation_latency_ms=latency_ms,
                total_latency_ms=latency_ms,
            )
        except Exception:
            pass

        return GenerateResponse(
            query=request.prompt,
            answer=answer,
            model_name=llm_service.model_name,
            latency_ms=latency_ms,
            tokens_generated=tokens_generated,
            device=llm_service.device,
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference error during generation: {str(e)}",
        )



@router.get(
    "/model-status",
    response_model=ModelStatusResponse,
    summary="Get model in-memory status",
    description="Returns whether the model is loaded in RAM, process memory usage, and target device.",
)
async def get_model_status() -> ModelStatusResponse:
    """Return current loaded state and memory utilization of the SLM."""
    return ModelStatusResponse(
        model_name=llm_service.model_name,
        is_loaded=llm_service.is_loaded,
        device=llm_service.device,
        memory_used_mb=llm_service.get_memory_usage_mb(),
        quantization_enabled=llm_service.quantization_enabled,
    )


@router.post(
    "/model-load",
    response_model=ModelStatusResponse,
    summary="Preload model into memory",
)
async def preload_model() -> ModelStatusResponse:
    """Explicitly trigger model loading into RAM."""
    try:
        llm_service.load_model()
        return await get_model_status()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load model into memory: {str(e)}",
        )


@router.post(
    "/model-unload",
    response_model=ModelStatusResponse,
    summary="Unload model to free RAM",
)
async def unload_model() -> ModelStatusResponse:
    """Explicitly release model weights and garbage collect RAM."""
    llm_service.unload_model()
    return await get_model_status()
