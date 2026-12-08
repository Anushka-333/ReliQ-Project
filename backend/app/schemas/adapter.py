"""Pydantic schemas for domain adapter loading, unloading, and status inspection."""

from datetime import datetime, timezone
from typing import Optional
from pydantic import BaseModel, Field


class LoadAdapterRequest(BaseModel):
    """Payload to attach a fine-tuned LoRA adapter to the base SLM."""

    adapter_path: str = Field(
        default="models/adapters/smollm2_cn_lora",
        description="Relative or absolute filesystem path to the trained LoRA adapter directory",
    )
    adapter_name: Optional[str] = Field(
        default="ReliQ Computer Networks LoRA (r=8)",
        description="Descriptive identifier for the fine-tuned adapter",
    )


class AdapterStatusResponse(BaseModel):
    """Current state of domain adaptation in the inference engine."""

    is_adapter_active: bool = Field(..., description="True if a LoRA adapter is currently attached")
    adapter_name: Optional[str] = Field(None, description="Name of the active LoRA adapter")
    adapter_path: Optional[str] = Field(None, description="Path where the active adapter is loaded from")
    base_model_name: str = Field(..., description="Underlying base model ID")
    device: str = Field(..., description="Execution device (e.g. cpu)")
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Status check timestamp",
    )
