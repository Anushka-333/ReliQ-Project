"""Application configuration management using Pydantic Settings."""

from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Global configuration settings for ReliQ."""

    APP_NAME: str = "ReliQ - Reliable Small Language Model Platform"
    APP_VERSION: str = "0.1.0-alpha"
    API_V1_STR: str = "/api/v1"
    DEBUG: bool = True

    # CORS configuration for local React frontend development
    CORS_ORIGINS: List[str] = [
        "http://localhost:3000",
        "http://localhost:5173",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:5173",
    ]

    # Model configuration
    BASE_MODEL_NAME: str = "HuggingFaceTB/SmolLM2-360M-Instruct"
    FALLBACK_MODEL_NAME: str = "HuggingFaceTB/SmolLM2-135M-Instruct"
    MAX_NEW_TOKENS: int = 256
    DEFAULT_TEMPERATURE: float = 0.2
    DEFAULT_TOP_P: float = 0.9
    MODEL_DEVICE: str = "cpu"
    ENABLE_DYNAMIC_QUANTIZATION: bool = True

    # RAG & Embedding configuration
    EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
    FAISS_INDEX_DIR: str = "data/faiss"
    DEFAULT_TOP_K: int = 3
    SIMILARITY_THRESHOLD: float = 0.30

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )


settings = Settings()
