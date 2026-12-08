"""Pydantic schemas for empirical evaluation results and 4-configuration benchmark summaries."""

from datetime import datetime, timezone
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class MetricScores(BaseModel):
    """Detailed automated metrics for a single prediction."""

    token_precision: float = Field(..., description="Lexical precision against reference answer")
    token_recall: float = Field(..., description="Lexical recall against reference answer")
    token_f1: float = Field(..., description="Token F1 score against gold reference")
    groundedness_score: float = Field(..., description="Percentage of tokens supported by retrieved context")
    relevance_score: float = Field(..., description="Cosine similarity between query and generated answer")
    citation_precision: float = Field(..., description="Ratio of valid citations to total citations")
    has_citations: bool = Field(..., description="Whether the answer contains source references")
    hallucinated_citations: int = Field(default=0, description="Count of invalid/fabricated citations")


class SinglePredictionResult(BaseModel):
    """Prediction and metrics for a single test item under a specific model configuration."""

    qa_id: str
    question: str
    reference_answer: str
    config_id: str = Field(..., description="e.g. 'config_1_base', 'config_3_base_rag'")
    config_name: str = Field(..., description="Human-readable configuration title")
    generated_answer: str
    latency_ms: float
    memory_mb: float
    metrics: MetricScores


class ConfigAggregateSummary(BaseModel):
    """Aggregate benchmark metrics for one model configuration across all test items."""

    config_id: str
    config_name: str
    avg_token_f1: float
    avg_groundedness: float
    avg_relevance: float
    avg_citation_precision: float
    total_hallucinated_citations: int
    avg_latency_ms: float
    avg_memory_mb: float
    sample_count: int


class BenchmarkReportResponse(BaseModel):
    """Full benchmark comparison payload for the frontend evaluation dashboard."""

    benchmark_name: str = "ReliQ 4-Configuration Reliability Benchmark"
    dataset_version: str = "1.0.0"
    total_test_items: int
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    configurations_summary: List[ConfigAggregateSummary]
    detailed_results: Optional[List[SinglePredictionResult]] = None
