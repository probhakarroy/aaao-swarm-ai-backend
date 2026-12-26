"""AAAO Swarm AI Backend Configuration

Loads settings from environment variables with sensible defaults.
Kaggle API credentials (KAGGLE_USERNAME, KAGGLE_KEY) are required and
must never be committed to git.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

try:
    from pydantic_settings import BaseSettings
except ImportError:  # pragma: no cover - fallback for older pydantic
    from pydantic import BaseSettings


class Settings(BaseSettings):
    # === Kaggle API credentials ===
    kaggle_username: str = os.getenv("KAGGLE_USERNAME", "")
    kaggle_key: str = os.getenv("KAGGLE_KEY", "")
    kaggle_json_path: str = os.getenv("KAGGLE_JSON_PATH", str(Path.home() / ".kaggle" / "kaggle.json"))

    # === Kaggle kernel defaults ===
    default_hardware: str = os.getenv("DEFAULT_HARDWARE", "cpu")  # cpu | gpu | tpu
    default_docker_image: str = os.getenv("DEFAULT_DOCKER_IMAGE", "python:3.11-slim")
    kernel_internet_enabled: bool = os.getenv("KERNEL_INTERNET_ENABLED", "true").lower() == "true"
    cpu_session_count: int = int(os.getenv("CPU_SESSION_COUNT", "3"))

    # === Session lifecycle ===
    session_expiry_hours: int = int(os.getenv("SESSION_EXPIRY_HOURS", "9"))
    session_drain_minutes_before_expiry: int = int(os.getenv("DRAIN_MINUTES_BEFORE_EXPIRY", "30"))
    session_replacement_timeout_seconds: int = int(os.getenv("SESSION_REPLACEMENT_TIMEOUT_SECONDS", "600"))
    health_check_interval_seconds: int = int(os.getenv("HEALTH_CHECK_INTERVAL_SECONDS", "30"))
    unhealthy_session_ttl_seconds: int = int(os.getenv("UNHEALTHY_SESSION_TTL_SECONDS", "300"))

    # === vLLM defaults ===
    vllm_port: int = int(os.getenv("VLLM_PORT", "8000"))
    vllm_workers: int = int(os.getenv("VLLM_WORKERS", "1"))
    vllm_max_model_len: Optional[int] = int(os.getenv("VLLM_MAX_MODEL_LEN")) if os.getenv("VLLM_MAX_MODEL_LEN") else None
    vllm_gpu_memory_utilization: float = float(os.getenv("VLLM_GPU_MEMORY_UTILIZATION", "0.90"))

    # === GPU/TPU on-demand ===
    gpu_tpu_idle_timeout_minutes: int = int(os.getenv("GPU_TPU_IDLE_TIMEOUT_MINUTES", "30"))
    gpu_tpu_max_concurrent: int = int(os.getenv("GPU_TPU_MAX_CONCURRENT", "2"))

    # === Inference router ===
    inference_timeout_seconds: int = int(os.getenv("INFERENCE_TIMEOUT_SECONDS", "120"))
    inference_max_retries: int = int(os.getenv("INFERENCE_MAX_RETRIES", "3"))

    # === Backend security ===
    backend_api_key: Optional[str] = os.getenv("BACKEND_API_KEY", None)
    backend_secret_key: str = os.getenv("BACKEND_SECRET_KEY", "change-me-in-production")
    backend_access_token_expire_minutes: int = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "30"))

    # === Database ===
    database_url: str = os.getenv("DATABASE_URL", "sqlite:///./aaao_swarm.db")

    # === Hugging Face ===
    hf_token: Optional[str] = os.getenv("HF_TOKEN", None)

    # === Server ===
    host: str = os.getenv("HOST", "0.0.0.0")
    port: int = int(os.getenv("PORT", "8000"))
    log_level: str = os.getenv("LOG_LEVEL", "info")
    environment: str = os.getenv("ENVIRONMENT", "development")
    debug: bool = os.getenv("DEBUG", "false").lower() == "true"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
