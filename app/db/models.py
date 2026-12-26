"""SQLAlchemy models for AAAO Swarm AI backend persistence.

Tables:
- sessions: Track Kaggle kernel sessions (CPU pool + on-demand GPU/TPU)
- models: Model registry entries with hardware/tag metadata
- metrics: Inference request metrics (latency, tokens, errors)
"""

from __future__ import annotations

import enum
from datetime import datetime
from typing import Optional

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Enum,
    Float,
    Integer,
    String,
    Text,
)
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

# Async engine for FastAPI compatibility
engine = create_async_engine(
    "sqlite+aiosqlite:///./aaao_swarm.db",
    connect_args={"check_same_thread": False},
)

AsyncSessionLocal = sessionmaker(
    engine, class_=AsyncSession, expire_on_commit=False
)

Base = declarative_base()


class SessionStatus(str, enum.Enum):
    provisioning = "provisioning"
    bootstrapping = "bootstrapping"
    healthy = "healthy"
    draining = "draining"
    unhealthy = "unhealthy"
    terminating = "terminating"
    terminated = "terminated"


class HardwareType(str, enum.Enum):
    cpu = "cpu"
    gpu = "gpu"
    tpu = "tpu"


class Session(Base):
    __tablename__ = "sessions"

    id = Column(String, primary_key=True, index=True)
    kernel_id = Column(String, index=True, nullable=True)  # Kaggle kernel id
    hardware = Column(Enum(HardwareType), default=HardwareType.cpu)
    model_id = Column(String, index=True, nullable=True)  # HF model repo id
    status = Column(Enum(SessionStatus), default=SessionStatus.provisioning)
    endpoint_url = Column(String, nullable=True)  # vLLM endpoint (http://<ip>:8000/v1)
    remaining_seconds = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)
    expires_at = Column(DateTime, nullable=True)
    request_count = Column(Integer, default=0, nullable=False)
    is_custom_model = Column(Boolean, default=False, nullable=False)
    tags = Column(Text, nullable=True)  # JSON-encoded list of tags


class Model(Base):
    __tablename__ = "models"

    id = Column(String, primary_key=True, index=True)  # HF repo id or custom slug
    name = Column(String, nullable=False)
    size_category = Column(String, nullable=True)  # small | medium | large | xlarge
    recommended_hardware = Column(String, default="cpu")  # cpu | gpu | tpu
    quantization = Column(String, default="none")  # fp16 | int8 | int4 | none
    max_model_len = Column(Integer, nullable=True)
    is_custom = Column(Boolean, default=False, nullable=False)
    tags = Column(Text, nullable=True)  # JSON-encoded list of tags
    description = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class Metric(Base):
    __tablename__ = "metrics"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    session_id = Column(String, index=True, nullable=True)
    endpoint = Column(String, nullable=True)
    latency_ms = Column(Float, nullable=True)
    tokens_generated = Column(Integer, default=0, nullable=False)
    status_code = Column(Integer, nullable=True)
    error = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


async def create_all() -> None:
    """Create all database tables."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
