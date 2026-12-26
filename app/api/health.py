"""Health check API endpoints for AAAO Swarm AI."""

from fastapi import APIRouter

router = APIRouter(tags=["health"])


@router.get("/health", response_model=dict, tags=["health"])
async def api_health():
    """API health check."""
    return {"status": "ok", "service": "aaao-swarm-ai-backend"}