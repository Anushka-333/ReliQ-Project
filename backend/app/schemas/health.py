"""Schemas for system status and health endpoints."""

from datetime import datetime, timezone
from typing import Dict, Any, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Basic health check response."""
    status: str = Field(default="ok", description="Current service health status")
    app_name: str = Field(..., description="Application name")
    version: str = Field(..., description="Current release version")
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC response timestamp",
    )


class MemoryInfo(BaseModel):
    """Host memory statistics in Gigabytes (GB)."""
    total_gb: float
    available_gb: float
    used_gb: float
    percent_used: float


class CPUInfo(BaseModel):
    """Host CPU information."""
    cpu_count_logical: int
    cpu_count_physical: Optional[int]
    cpu_percent: float


class SystemInfoResponse(BaseModel):
    """Detailed hardware and execution environment report."""
    status: str = "ok"
    platform: str
    python_version: str
    cpu: CPUInfo
    memory: MemoryInfo
    target_model: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
