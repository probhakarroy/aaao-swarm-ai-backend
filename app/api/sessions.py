"""Session API endpoints for AAAO Swarm AI.

Handles CRUD and lifecycle operations for Kaggle kernel sessions.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status
from sqlalchemy import select

from app.db.models import Session as DBSession, SessionStatus, HardwareType, engine
from app.core.kaggle_client import KaggleClient, KaggleClientError
from app.core.config import get_settings
from app.core.session_manager import SessionManager

router = APIRouter(tags=["sessions"])

# Shared session manager instance (set during app lifespan)
_session_manager: SessionManager | None = None


def set_session_manager(mgr: SessionManager) -> None:
    """Called by main.py lifespan to inject the shared SessionManager."""
    global _session_manager
    _session_manager = mgr


@router.get("/sessions", tags=["sessions"])
async def list_sessions():
    """List all active vLLM sessions with health & uptime."""
    async with engine.begin() as conn:
        result = await conn.execute(select(DBSession))
        sessions = result.scalars().all()

    output = []
    for s in sessions:
        output.append(
            {
                "id": s.id,
                "hardware": s.hardware.value,
                "model_id": s.model_id,
                "status": s.status.value,
                "endpoint_url": s.endpoint_url,
                "remaining_seconds": s.remaining_seconds,
                "request_count": s.request_count,
                "is_custom_model": s.is_custom_model,
                "tags": s.tags,
                "created_at": s.created_at.isoformat() if s.created_at else None,
            }
        )
    return {"sessions": output, "count": len(output)}


@router.post("/sessions", tags=["sessions"])
async def spin_cpu_session():
    """Spin a new CPU vLLM session."""
    if _session_manager is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Session manager not initialized",
        )
    new_session = await _session_manager._spin_new_cpu_session()
    if not new_session:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to spin CPU session",
        )
    return {
        "message": "CPU session spinning initiated",
        "session_id": new_session.id,
        "kernel_id": new_session.kernel_id,
        "status": new_session.status.value,
        "endpoint_url": new_session.endpoint_url,
    }


@router.delete("/sessions/{session_id}", tags=["sessions"])
async def terminate_session(session_id: str):
    """Terminate a Kaggle kernel session."""
    if _session_manager is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Session manager not initialized",
        )
    try:
        _session_manager.kaggle.terminate_kernel(session_id)
        await _session_manager._remove_session(session_id)
        return {"message": "Session terminated", "kernel_id": session_id}
    except KaggleClientError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )


@router.get("/sessions/{session_id}/status", tags=["sessions"])
async def session_status(session_id: str):
    """Get session health and remaining time."""
    async with engine.begin() as conn:
        result = await conn.execute(
            select(DBSession).where(DBSession.id == session_id)
        )
        s = result.scalar_one_or_none()

    if not s:
        raise HTTPException(status_code=404, detail="Session not found")

    return {
        "id": s.id,
        "hardware": s.hardware.value,
        "status": s.status.value,
        "endpoint_url": s.endpoint_url,
        "remaining_seconds": s.remaining_seconds,
        "request_count": s.request_count,
        "model_id": s.model_id,
        "created_at": s.created_at.isoformat() if s.created_at else None,
    }
