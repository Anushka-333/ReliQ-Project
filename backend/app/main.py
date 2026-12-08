"""ReliQ - Reliable Small Language Model Platform FastAPI Main Entrypoint."""

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.core.config import settings
from backend.app.db.database import init_db
from backend.app.routes.health import router as health_router
from backend.app.routes.llm import router as llm_router
from backend.app.routes.rag import router as rag_router
from backend.app.routes.adapter import router as adapter_router
from backend.app.routes.evaluation import router as evaluation_router
from backend.app.routes.history import router as history_router


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan context manager for startup and shutdown events."""
    # Startup: logging initialization, health verification, DB schema setup
    print(f"[ReliQ Engine] Starting {settings.APP_NAME} v{settings.APP_VERSION}")
    init_db()
    yield
    # Shutdown: cleanup caches or model resources
    print("[ReliQ Engine] Shutting down service gracefully...")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "Backend API for ReliQ: A Reliable Small Language Model Platform "
        "investigating domain adaptation and RAG for hallucination reduction."
    ),
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# Configure Cross-Origin Resource Sharing (CORS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount API routers under versioned prefix
app.include_router(health_router, prefix=settings.API_V1_STR)
app.include_router(llm_router, prefix=settings.API_V1_STR)
app.include_router(rag_router, prefix=settings.API_V1_STR)
app.include_router(adapter_router, prefix=settings.API_V1_STR)
app.include_router(evaluation_router, prefix=settings.API_V1_STR)
app.include_router(history_router, prefix=settings.API_V1_STR)



@app.get("/", summary="Root welcome endpoint")
async def root() -> JSONResponse:
    """Root landing endpoint providing service identification and docs link."""
    return JSONResponse(
        content={
            "service": settings.APP_NAME,
            "version": settings.APP_VERSION,
            "status": "operational",
            "documentation": "/docs",
            "health": f"{settings.API_V1_STR}/health",
            "system_info": f"{settings.API_V1_STR}/system-info",
        }
    )
