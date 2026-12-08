"""Pydantic schemas for LLM inference, generation requests, and model status."""

from datetime import datetime, timezone
from typing import Optional
from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    """Payload for question generation / inference."""

    prompt: str = Field(
        ...,
        min_length=2,
        max_length=2000,
        description="User question or instruction to be processed by the SLM",
        examples=["What is the purpose of the 3-way handshake in TCP?"],
    )
    system_prompt: Optional[str] = Field(
        default=None,
        description="Optional custom system instruction overriding default domain persona",
        examples=["You are a helpful Computer Networks teaching assistant."],
    )
    max_new_tokens: int = Field(
        default=256,
        ge=16,
        le=1024,
        description="Maximum novel tokens to generate",
    )
    temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=2.0,
        description="Sampling temperature; lower values ensure more deterministic technical accuracy",
    )
    top_p: float = Field(
        default=0.9,
        ge=0.1,
        le=1.0,
        description="Nucleus sampling threshold",
    )


class GenerateResponse(BaseModel):
    """Structured response from the SLM inference engine."""

    query: str = Field(..., description="Original user prompt")
    answer: str = Field(..., description="Generated text response from the model")
    model_name: str = Field(..., description="Exact identifier of the model used")
    latency_ms: float = Field(..., description="End-to-end inference latency in milliseconds")
    tokens_generated: int = Field(..., description="Number of tokens generated in response")
    device: str = Field(..., description="Hardware execution device (e.g. cpu)")
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Response generation UTC timestamp",
    )


class ModelStatusResponse(BaseModel):
    """Current in-memory status of the language model."""

    model_name: str = Field(..., description="Target candidate model ID")
    is_loaded: bool = Field(..., description="Whether model weights are resident in RAM")
    device: str = Field(..., description="Target execution device (e.g., cpu)")
    memory_used_mb: float = Field(..., description="Approximate RAM currently utilized by the process in MB")
    quantization_enabled: bool = Field(..., description="Whether dynamic quantization is active")
