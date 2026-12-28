# AAAO Swarm AI — Backend

## Overview

AAAO Swarm AI (Always Available And Always On Swarm AI) is a 24/7 orchestration system that manages multiple concurrent Kaggle kernel/session instances (CPU, GPU, TPU), serves open-weight LLMs via vLLM, and exposes inference endpoints for agents.

This repository is the **Python FastAPI backend** that handles:
- Kaggle kernel provisioning and lifecycle management
- Session pool management with expiry recycling
- Model deployment to vLLM servers
- Inference routing and load balancing
- 24/7 uptime monitoring and auto-restart

## Prerequisites

- Kaggle API credentials: `KAGGLE_USERNAME` and `KAGGLE_KEY`
- Python 3.11+
- [uv](https://github.com/astral-sh/uv) — fast Python package installer and resolver
- Docker (optional, for containerized deployment)

## Quick Start (Local Development)

### 1. Install Dependencies

```bash
cd aaao-swarm-ai-backend
uv sync
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env with your Kaggle credentials:
# KAGGLE_USERNAME=your_username
# KAGGLE_KEY=your_key
```

### 3. Run the Backend

```bash
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
```

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The backend will be available at `http://localhost:8000`.

### 4. Verify it's running

```bash
curl http://localhost:8000/health
# Should return: {"status":"ok","service":"aaao-swarm-ai-backend"}
```

### 5. List sessions

```bash
curl http://localhost:8000/api/v1/sessions
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Health check |
| GET | `/metrics` | Prometheus-style metrics |
| GET | `/api/v1/sessions` | List all active vLLM sessions |
| POST | `/api/v1/sessions` | Spin a new CPU vLLM session |
| DELETE | `/api/v1/sessions/{id}` | Terminate a session |
| GET | `/api/v1/sessions/{id}/status` | Get session health and remaining time |
| GET | `/api/v1/models` | List models in registry |
| POST | `/api/v1/models/deploy` | Deploy model to GPU/TPU vLLM session |
| POST | `/api/v1/inference/chat/completions` | Proxy inference to healthy vLLM session |
| GET | `/api/v1/health` | API health check |

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    AAAO Swarm AI Backend                       │
│                                                                  │
│  +----------------------+    +----------------------+       │
│  | FastAPI Application  |    | PostgreSQL/SQLite    |       │
│  | (main.py)            |    | (sessions, models)   |       │
│  +----------+-----------+    +----------+-----------+       │
│            │                       │                  │
│            ▼                       ▼                  │
│  +----------------------+    +----------------------+       │
│  | Session Manager      |    | Model Deployer       |       │
│  | (session_manager.py) |    | (model_deployer.py)  |       │
│  +----------+-----------+    +----------+-----------+       │
│            │                       │                  │
│            ▼                       ▼                  │
│  +----------------------+    +----------------------+       │
│  | Kaggle Client        |    | Scheduler            |       │
│  | (kaggle_client.py)   |    | (scheduler.py)       |       │
│  +----------------------+    +----------------------+       │
│            │                       │                  │
│            ▼                       ▼                  │
│  +----------------------+    +----------------------+       │
│  | Kaggle API           |    | 24/7 Loop            |       │
│  | (https://www.kaggle.│    | (health checks,     │
│   .api/v1/...)         |    |  session recycling) │
│  +----------------------+    +----------------------+       │
└─────────────────────────────────────────────────────────────────┘
```

## Docker Deployment

```bash
# Build and run with Docker Compose
docker compose up --build -d
```

Or build and run manually:

```bash
# Build the image
docker build -t aaao-swarm-ai-backend .

# Run with Kaggle credentials mounted
docker run -d \
  -p 8000:8000 \
  -v $HOME/.kaggle:/root/.kaggle \
  -e KAGGLE_USERNAME=your_username \
  -e KAGGLE_KEY=your_key \
  aaao-swarm-ai-backend
```

## Development

### Project Structure

```
aaao_swarm_ai_backend/
├── app/
│   ├── api/           # API route handlers
│   ├── core/          # Config, kaggle client, session manager, etc.
│   ├── db/            # SQLAlchemy models
│   ├── scripts/       # Bootstrap scripts for kernels
│   ├── worker/        # Background tasks
│   └── main.py        # FastAPI entrypoint
├── Dockerfile         # Container build definition
├── docker-compose.yml # Local development orchestration
├── requirements.txt   # Python dependencies
└── .env.example      # Environment variable template
```

### Adding New Models

1. Add model metadata to the registry via `POST /api/v1/models` or directly in the DB
2. The model registry stores: `id`, `name`, `size_category`, `recommended_hardware`, `quantization`, `tags`
3. Use the frontend dashboard to deploy models one-click

### Session Expiry Recycling

- CPU kernels typically expire after 9 hours (configurable via `SESSION_EXPIRY_HOURS`)
- The expiry watcher polls remaining time and drains sessions within 30 minutes of expiry
- New sessions are spun up to maintain continuous coverage (zero-gap)

### GPU/TPU On-Demand Deployment

- GPU/TPU sessions are **not** kept warm; they are provisioned only when needed
- After an idle timeout (default 30 minutes), the session is torn down
- Large models (32B+ parameters) require GPU/TPU hardware

## Security

- Kaggle API credentials (`KAGGLE_USERNAME`, `KAGGLE_KEY`) are **never** committed to git
- Store them as environment variables or in `~/.kaggle/kaggle.json`
- Backend API can be protected with `BACKEND_API_KEY`
- vLLM session IPs are ephemeral and only known to the backend

## CI/CD

- GitHub Actions: lint, test, build Docker images on push to `main`
- Deploy to a VPS/cloud instance with Docker Compose
- Frontend deployed to Vercel/Netlify or self-hosted Next.js

## License

MIT