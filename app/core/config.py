"""AAAO Swarm AI Backend Configuration

Loads settings from environment variables with sensible defaults.
Kaggle API credentials (KAGGLE_USERNAME, KAGGLE_KEY) are required and
must never be committed to git.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # === Kaggle API credentials ===
    kaggle_username: str = ""
    kaggle_key: str = ""
    kaggle_json_path: str = str(Path.home() / ".kaggle" / "kaggle.json")

    # === Kaggle kernel defaults ===
    default_hardware: str = "cpu"  # cpu | gpu | tpu
    default_docker_image: str = "python:3.11-slim"
    kernel_internet_enabled: bool = True
    cpu_session_count: int = 3

    # === Session lifecycle ===
    session_expiry_hours: int = 9
    session_drain_minutes_before_expiry: int = 30
    session_replacement_timeout_seconds: int = 600
    health_check_interval_seconds: int = 30
    unhealthy_session_ttl_seconds: int = 300

    # === vLLM defaults ===
    vllm_port: int = 8000
    vllm_workers: int = 1
    vllm_max_model_len: Optional[int] = None
    vllm_gpu_memory_utilization: float = 0.90

    # === GPU/TPU on-demand ===
    gpu_tpu_idle_timeout_minutes: int = 30
    gpu_tpu_max_concurrent: int = 2

    # === Inference router ===
    inference_timeout_seconds: int = 120
    inference_max_retries: int = 3

    # === Backend security ===
    backend_api_key: Optional[str] = None
    backend_secret_key: str = "change-me-in-production"
    backend_access_token_expire_minutes: int = 30

    # === Database ===
    database_url: str = "sqlite:///./aaao_swarm.db"

    # === Hugging Face ===
    hf_token: Optional[str] = None

    # === Server ===
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "info"
    environment: str = "development"
    debug: bool = False

    @field_validator("kernel_internet_enabled", "debug", mode="before")
    @classmethod
    def _parse_bool(cls, v):
        if isinstance(v, str):
            return v.lower() in ("true", "1", "yes", "on")
        return v

    @field_validator("vllm_max_model_len", mode="before")
    @classmethod
    def _parse_optional_int(cls, v):
        if v is None or v == "" or (isinstance(v, str) and v.lower() in ("none", "null")):
            return None
        if isinstance(v, str):
            return int(v)
        return v

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": False,
        "env_prefix": "",
    }


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
