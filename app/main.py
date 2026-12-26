"""AAAO Swarm AI FastAPI Backend Main Entrypoint.

Starts the FastAPI server, initializes the scheduler, and runs the
24/7 session management loop.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from ..core.config import settings
from ..core.scheduler import Scheduler
from ..core.kaggle_client import KaggleClient
from ..db.models import engine, create_all  # type: ignore

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("aaao.main")

# ---------------------------------------------------------------------------
# Lifespan: start-up and shut-down
# ---------------------------------------------------------------------------

kaggle_client: KaggleClient | None = None
scheduler: Scheduler | None = None


async def start_kaggle_client() -> KaggleClient:
    """Initialize and authenticate the Kaggle API client."""
    client = KaggleClient()
    await client.authenticate()  # type: ignore[await-global]
    return client


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan context manager."""
    global kaggle_client, scheduler

    logger.info("Starting AAAO Swarm AI backend...")

    # 1. Initialize Kaggle client
    kaggle_client = await start_kaggle_client()

    # 2. Initialize session manager and scheduler
    from ..core.session_manager import SessionManager
    session_manager = SessionManager(kaggle_client)

    # 3. Ensure DB tables exist
    await create_all()

    # 4. Inject session manager into sessions router
    from .api.sessions import set_session_manager
    set_session_manager(session_manager)

    # Inject session manager into inference router
    from .api.inference import set_session_manager as set_inference_session_manager
    set_inference_session_manager(session_manager)

    # 5. Initialize and start scheduler
    scheduler = Scheduler(kaggle_client, session_manager)
    await scheduler.start()

    logger.info("AAAO Swarm AI backend is running")

    yield  # App runs here

    # 5. Clean shutdown
    logger.info("Shutting down AAAO Swarm AI backend...")
    if scheduler:
        await scheduler.stop()
    if kaggle_client:
        pass  # No explicit close needed for requests.Session


# ---------------------------------------------------------------------------
# FastAPI app factory
# ---------------------------------------------------------------------------

def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="AAAO Swarm AI",
        description="24/7 orchestration system for Kaggle kernel LLM sessions",
        version="0.1.0",
        lifespan=lifespan,
    )

    # CORS - configure for frontend domain in production
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Replace with specific frontend URL in prod
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------------
    # Health endpoints
    # ------------------------------------------------------------------

    @app.get("/health", include_in_schema=False)
    async def health_check():
        """Simple health check."""
        return {"status": "ok", "service": "aaao-swarm-ai-backend"}

    @app.get("/metrics", include_in_schema=False)
    async def metrics():
        """Prometheus-style metrics endpoint with real session data."""
        from ..db.models import Session as DBSession, SessionStatus, HardwareType, engine
        from sqlalchemy import select, func

        async with engine.begin() as conn:
            total = await conn.execute(select(func.count(DBSession.id)))
            total_sessions = total.scalar() or 0

            healthy = await conn.execute(
                select(func.count(DBSession.id)).where(
                    DBSession.status == SessionStatus.healthy
                )
            )
            healthy_sessions = healthy.scalar() or 0

            draining = await conn.execute(
                select(func.count(DBSession.id)).where(
                    DBSession.status == SessionStatus.draining
                )
            )
            draining_sessions = draining.scalar() or 0

            unhealthy = await conn.execute(
                select(func.count(DBSession.id)).where(
                    DBSession.status == SessionStatus.unhealthy
                )
            )
            unhealthy_sessions = unhealthy.scalar() or 0

            cpu = await conn.execute(
                select(func.count(DBSession.id)).where(
                    DBSession.hardware == HardwareType.cpu
                )
            )
            cpu_sessions = cpu.scalar() or 0

            gpu = await conn.execute(
                select(func.count(DBSession.id)).where(
                    DBSession.hardware == HardwareType.gpu
                )
            )
            gpu_sessions = gpu.scalar() or 0

            tpu = await conn.execute(
                select(func.count(DBSession.id)).where(
                    DBSession.hardware == HardwareType.tpu
                )
            )
            tpu_sessions = tpu.scalar() or 0

            total_requests = await conn.execute(
                select(func.coalesce(func.sum(DBSession.request_count), 0))
            )
            total_request_count = total_requests.scalar() or 0

        return {
            "service": "aaao-swarm-ai-backend",
            "metrics": {
                "total_sessions": total_sessions,
                "healthy_sessions": healthy_sessions,
                "draining_sessions": draining_sessions,
                "unhealthy_sessions": unhealthy_sessions,
                "cpu_sessions": cpu_sessions,
                "gpu_sessions": gpu_sessions,
                "tpu_sessions": tpu_sessions,
                "total_requests": total_request_count,
            },
        }

    # ------------------------------------------------------------------
    # API Router inclusion (modular)
    # ------------------------------------------------------------------

    from .api.sessions import router as sessions_router
    from .api.models import router as models_router
    from .api.inference import router as inference_router
    from .api.health import router as health_router

    app.include_router(sessions_router, prefix="/api/v1", tags=["sessions"])
    app.include_router(models_router, prefix="/api/v1", tags=["models"])
    app.include_router(inference_router, prefix="/api/v1", tags=["inference"])
    app.include_router(health_router, prefix="/api/v1", tags=["health"])

    return app


app = create_app()

# ------------------------------------------------------------------
# Root endpoint
# ------------------------------------------------------------------

@app.get("/")
async def root():
    """Root endpoint with basic info."""
    return {
        "service": "AAAO Swarm AI",
        "version": "0.1.0",
        "docs": "/docs",
    }