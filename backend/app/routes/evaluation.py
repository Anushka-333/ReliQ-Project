"""API endpoints for serving benchmark evaluation results and running experimental evaluations."""

import json
from pathlib import Path
from fastapi import APIRouter, HTTPException, status
from backend.app.schemas.evaluation import BenchmarkReportResponse

router = APIRouter(prefix="/evaluation", tags=["Reliability Evaluation & Benchmarking"])


@router.get(
    "/results",
    response_model=BenchmarkReportResponse,
    summary="Get 4-configuration benchmark results",
    description="Returns aggregate comparative metrics across Base, LoRA, Base+RAG, and LoRA+RAG configurations.",
)
async def get_benchmark_results() -> BenchmarkReportResponse:
    """Load and return the pre-computed benchmark report from experiments directory."""
    workspace = Path(__file__).resolve().parents[3]
    results_file = workspace / "experiments" / "benchmark_results.json"

    if not results_file.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Benchmark results not found. Please run evaluation/benchmark_runner.py first.",
        )

    try:
        with open(results_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        return BenchmarkReportResponse(**data)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to read benchmark report: {str(e)}",
        )
