# AAAO Swarm AI Backend Dockerfile
# Multi-stage build for FastAPI backend with vLLM using uv package manager

FROM python:3.11-slim AS builder

# Install uv and system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && curl -LsSf https://astral.sh/uv/install.sh | sh

# Set working directory
WORKDIR /app

# Install Python dependencies first (layer caching)
COPY requirements.txt .
ENV UV_COMPILE_BYTECODE=1
ENV UV_LINK_MODE=copy
RUN /root/.cargo/bin/uv pip install --no-cache --system -r requirements.txt

FROM python:3.11-slim AS runtime

# Create app user (non-root)
RUN useradd --create-home --shell /bin/bash app

# Install system deps for vLLM (CPU version) and uv
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && curl -LsSf https://astral.sh/uv/install.sh | sh

# Set working directory
WORKDIR /app

# Copy application code
COPY aaao_swarm_ai_backend/app /app/aaao_swarm_ai_backend/app
COPY aaao_swarm_ai_backend/scripts /app/scripts
COPY aaao_swarm_ai_backend/.env.example /app/.env.example

# Set user
USER app

# Expose vLLM API port and backend API port
EXPOSE 8000 8001

# Environment variables (set via docker-compose or runtime)
ENV KAGGLE_USERNAME=""
ENV KAGGLE_KEY=""
ENV DEFAULT_HARDWARE="cpu"
ENV CPU_SESSION_COUNT="3"
ENV SESSION_EXPIRY_HOURS="9"
ENV SESSION_DRAIN_MINUTES_BEFORE_EXPIRY="30"
ENV VLLM_PORT="8000"
ENV VLLM_GPU_MEMORY_UTILIZATION="0.90"
ENV GPU_TPU_IDLE_TIMEOUT_MINUTES="30"
ENV ENVIRONMENT="development"
ENV LOG_LEVEL="info"

# Entry point
WORKDIR /app
CMD ["/root/.cargo/bin/uv", "run", "uvicorn", "aaao_swarm_ai_backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]