"""System health, status, and hardware resource monitoring routes."""

import platform
import sys
import psutil
from fastapi import APIRouter

from backend.app.core.config import settings
from backend.app.schemas.health import (
    HealthResponse,
    SystemInfoResponse,
    MemoryInfo,
    CPUInfo,
)

router = APIRouter(prefix="", tags=["Health & System"])


@router.get("/health", response_model=HealthResponse, summary="Basic service health")
async def get_health() -> HealthResponse:
    """Return quick confirmation that the FastAPI service is active."""
    return HealthResponse(
        status="ok",
        app_name=settings.APP_NAME,
        version=settings.APP_VERSION,
    )


@router.get("/system-info", response_model=SystemInfoResponse, summary="Host system diagnostics")
async def get_system_info() -> SystemInfoResponse:
    """Return host platform, CPU, and RAM metrics.

    Vital for verifying local hardware headroom before running SLM inference.
    """
    mem = psutil.virtual_memory()
    bytes_to_gb = 1024 ** 3

    memory_info = MemoryInfo(
        total_gb=round(mem.total / bytes_to_gb, 2),
        available_gb=round(mem.available / bytes_to_gb, 2),
        used_gb=round(mem.used / bytes_to_gb, 2),
        percent_used=mem.percent,
    )

    cpu_info = CPUInfo(
        cpu_count_logical=psutil.cpu_count(logical=True) or 0,
        cpu_count_physical=psutil.cpu_count(logical=False),
        cpu_percent=psutil.cpu_percent(interval=0.1),
    )

    return SystemInfoResponse(
        status="ok",
        platform=platform.platform(),
        python_version=sys.version.split()[0],
        cpu=cpu_info,
        memory=memory_info,
        target_model=settings.BASE_MODEL_NAME,
    )
