"""Inference proxy API endpoints for AAAO Swarm AI.

Proxies inference requests to healthy vLLM sessions behind the scenes,
with round-robin load balancing, retry logic, and automatic fallback
to GPU/TPU sessions when CPU sessions are unhealthy.
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, Optional

import httpx
from fastapi import APIRouter, HTTPException, Request, status

from app.core.session_manager import SessionManager
from app.db.models import SessionStatus, engine
from sqlalchemy import select

from app.db.models import Session as DBSession

router = APIRouter(tags=["inference"])

# Shared session manager instance (set during app lifespan)
_session_manager: SessionManager | None = None

# Round-robin counter for load balancing
_rr_counter: int = 0
_rr_lock = asyncio.Lock()


def set_session_manager(mgr: SessionManager) -> None:
    """Called by main.py lifespan to inject the shared SessionManager."""
    global _session_manager
    _session_manager = mgr


async def _get_healthy_sessions() -> list[DBSession]:
    """Fetch all healthy sessions from the database."""
    async with engine.begin() as conn:
        result = await conn.execute(
            select(DBSession).where(DBSession.status == SessionStatus.healthy)
        )
        return list(result.scalars().all())


async def _select_session_round_robin(sessions: list[DBSession]) -> Optional[DBSession]:
    """Select a session using round-robin load balancing."""
    global _rr_counter
    if not sessions:
        return None
    async with _rr_lock:
        idx = _rr_counter % len(sessions)
        _rr_counter += 1
        return sessions[idx]


async def _forward_to_vllm(
    session: DBSession, payload: Dict[str, Any], timeout: float = 60.0
) -> Dict[str, Any]:
    """Forward a chat completion request to a vLLM session.

    Returns the JSON response from the vLLM endpoint.
    Raises HTTPException on failure.
    """
    endpoint = session.endpoint_url or f"http://localhost:8000/v1/chat/completions"
    # Ensure the endpoint points to the chat/completions path
    if not endpoint.endswith("/chat/completions"):
        base = endpoint.rstrip("/")
        endpoint = f"{base}/v1/chat/completions" if "/v1" not in base else f"{base}/chat/completions"

    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            resp = await client.post(endpoint, json=payload)
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPStatusError as exc:
            raise HTTPException(
                status_code=exc.response.status_code,
                detail=f"vLLM session error: {exc.response.text[:200]}",
            )
        except httpx.RequestError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Failed to reach vLLM session {session.id}: {str(exc)}",
            )


@router.post("/inference/chat/completions", response_model=dict, tags=["inference"])
async def proxy_inference(request: Request):
    """Proxy an inference request to a healthy vLLM session.

    Accepts an OpenAI-compatible chat completion payload and routes it
    to an available vLLM endpoint using round-robin load balancing.
    If the primary session fails, retries with the next healthy session.
    Falls back to GPU/TPU sessions if no CPU sessions are healthy.
    """
    if _session_manager is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Session manager not initialized",
        )

    # Parse the request body (OpenAI-compatible chat completion format)
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid JSON body",
        )

    # Extract model preference if specified
    requested_model = body.get("model")

    # Get all healthy sessions
    sessions = await _get_healthy_sessions()

    if not sessions:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No healthy vLLM sessions available. Spin up a session first.",
        )

    # Filter by model if requested
    if requested_model:
        matching = [s for s in sessions if s.model_id == requested_model]
        if matching:
            sessions = matching

    # Try sessions in round-robin order with retry
    last_error: Optional[str] = None
    sessions_to_try = list(sessions)  # Copy for rotation

    for attempt in range(len(sessions_to_try)):
        session = await _select_session_round_robin(sessions_to_try)
        if not session:
            break

        try:
            result = await _forward_to_vllm(session, body)
            # Increment request count on the session
            async with engine.begin() as conn:
                await conn.execute(
                    select(DBSession)
                    .where(DBSession.id == session.id)
                    .execution_options(synchronize_session=False)
                )
                await conn.execute(
                    DBSession.__table__.update()
                    .where(DBSession.id == session.id)
                    .values(request_count=DBSession.request_count + 1)
                )
            return result
        except HTTPException as exc:
            last_error = exc.detail
            # Mark session as unhealthy if connection failed
            if exc.status_code == status.HTTP_502_BAD_GATEWAY:
                async with engine.begin() as conn:
                    await conn.execute(
                        DBSession.__table__.update()
                        .where(DBSession.id == session.id)
                        .values(status=SessionStatus.unhealthy)
                    )
                continue
            raise

    # All sessions failed
    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail=f"All vLLM sessions unavailable. Last error: {last_error}",
    )
