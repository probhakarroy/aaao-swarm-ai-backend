"""Session Manager for AAAO Swarm AI.

Maintains N concurrent Kaggle CPU kernel sessions running vLLM.
Responsible for session lifecycle: spin, health check, expiry detection, recycling.
"""

from __future__ import annotations

import asyncio
import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

from sqlalchemy import select

import aiohttp

from app.core.config import settings
from app.db.models import Session as DBSession, SessionStatus, HardwareType, engine
from app.core.kaggle_client import KaggleClient, KaggleClientError

logger = logging.getLogger("aaao.session_manager")


class SessionManager:
    """Manages a pool of Kaggle CPU kernel sessions running vLLM."""

    def __init__(
        self, kaggle_client: KaggleClient, target_count: Optional[int] = None
    ) -> None:
        self.kaggle = kaggle_client
        self.target_count = target_count or settings.cpu_session_count
        self.sessions: Dict[str, DBSession] = {}  # in-memory cache
        self._lock = asyncio.Lock()

    async def initialize(self) -> None:
        """Ensure target number of CPU sessions are alive after restart."""
        async with self._lock:
            existing = await self._fetch_existing_sessions()
            for db_session in existing:
                self.sessions[db_session.id] = db_session
                if db_session.status in (
                    SessionStatus.terminated,
                    SessionStatus.unhealthy,
                ):
                    # Will be replaced below
                    await self._remove_session(db_session.id)

            needed = self.target_count - len(self.sessions)
            if needed > 0:
                logger.info("Initializing %d new CPU sessions", needed)
                for _ in range(needed):
                    await self._spin_new_cpu_session()

    async def _fetch_existing_sessions(self) -> List[DBSession]:
        """Load session state from DB on startup."""
        async with engine.begin() as conn:
            result = await conn.execute(
                select(DBSession).where(DBSession.hardware == HardwareType.cpu)
            )
            return result.scalars().all()

    async def get_healthy_sessions(self) -> List[DBSession]:
        """Return sessions that are healthy and accept inference requests."""
        healthy = []
        for sid, s in self.sessions.items():
            if s.status == SessionStatus.healthy and s.remaining_seconds is not None:
                if s.remaining_seconds > settings.session_drain_minutes_before_expiry * 60:
                    healthy.append(s)
        return healthy

    async def get_draining_sessions(self) -> List[DBSession]:
        """Return sessions approaching expiry (within drain threshold)."""
        draining = []
        for sid, s in self.sessions.items():
            if s.status == SessionStatus.draining:
                draining.append(s)
        return draining

    async def _spin_new_cpu_session(self) -> Optional[DBSession]:
        """Create a new Kaggle CPU kernel and boot vLLM."""
        try:
            # Kaggle client uses sync requests; run in executor to avoid blocking
            loop = asyncio.get_running_loop()
            create_result = await loop.run_in_executor(
                None,
                lambda: self.kaggle.create_kernel(
                    kernel_id=f"aaao-cpu-{os.getpid()}-{id(self)}",
                    hardware_type="cpu",
                    internet_enabled=True,
                    docker_image=settings.default_docker_image,
                ),
            )
            kernel_id = str(create_result.get("id", create_result))
            logger.info("Created Kaggle CPU kernel %s", kernel_id)

            # Push bootstrap script
            await loop.run_in_executor(
                None,
                lambda: self.kaggle.push_kernel_code(kernel_id, "scripts/setup_kernel.sh"),
            )

            # Wait for kernel to become healthy
            timeout = 300  # 5 minutes max
            deadline = asyncio.get_running_loop().time() + timeout
            healthy = False

            while asyncio.get_running_loop().time() < deadline:
                status = await loop.run_in_executor(
                    None, lambda: self.kaggle.get_kernel_status(kernel_id)
                )
                state = status.get("state", "")
                if state == "complete":
                    healthy = True
                    break
                await asyncio.sleep(5)

            if not healthy:
                logger.warning("Kernel %s never became healthy, terminating", kernel_id)
                await loop.run_in_executor(
                    None, lambda: self.kaggle.terminate_kernel(kernel_id)
                )
                return None

            # Get remaining time
            remaining = await loop.run_in_executor(
                None, lambda: self.kaggle.get_kernel_remaining_time(kernel_id)
            )

            # Build DB session entry
            ip = status.get("ip", "") if status else ""
            db_session = DBSession(
                id=kernel_id,
                kernel_id=kernel_id,
                hardware=HardwareType.cpu,
                status=SessionStatus.bootstrapping,
                endpoint_url=f"http://{ip}:{settings.vllm_port}/v1",
                remaining_seconds=remaining,
                is_custom_model=False,
                tags=None,
            )
            self.sessions[kernel_id] = db_session

            # Persist to DB
            async with engine.begin() as conn:
                await conn.execute(
                    DBSession.__table__.insert().on_conflict_replace().values(
                        id=db_session.id,
                        kernel_id=db_session.kernel_id,
                        hardware=db_session.hardware,
                        status=db_session.status,
                        endpoint_url=db_session.endpoint_url,
                        remaining_seconds=db_session.remaining_seconds,
                        created_at=db_session.created_at,
                        updated_at=db_session.updated_at,
                        expires_at=db_session.expires_at,
                        request_count=db_session.request_count,
                        is_custom_model=db_session.is_custom_model,
                        tags=db_session.tags,
                    )
                )

            logger.info(
                "CPU session %s is healthy, remaining time: %d seconds",
                kernel_id,
                remaining,
            )
            return db_session

        except KaggleClientError as exc:
            logger.error("Failed to spin CPU session: %s", exc)
            return None

    async def refresh_session(self, session_id: str) -> Optional[DBSession]:
        """Refresh a session's remaining time from Kaggle API."""
        try:
            loop = asyncio.get_running_loop()
            remaining = await loop.run_in_executor(
                None, lambda: self.kaggle.get_kernel_remaining_time(session_id)
            )
            async with engine.begin() as conn:
                await conn.execute(
                    DBSession.__table__.update()
                    .where(DBSession.id == session_id)
                    .values(
                        remaining_seconds=remaining,
                        updated_at=datetime.utcnow(),
                    )
                )
            if session_id in self.sessions:
                self.sessions[session_id].remaining_seconds = remaining
            return self.sessions.get(session_id)
        except KaggleClientError as exc:
            logger.error("Failed to refresh session %s: %s", session_id, exc)
            return None

    async def mark_draining(self, session_id: str) -> None:
        """Mark a session as draining - stop accepting new requests."""
        if session_id in self.sessions:
            self.sessions[session_id].status = SessionStatus.draining
            async with engine.begin() as conn:
                await conn.execute(
                    DBSession.__table__.update()
                    .where(DBSession.id == session_id)
                    .values(
                        status=SessionStatus.draining,
                        updated_at=datetime.utcnow(),
                    )
                )
            logger.info("Session %s marked as draining", session_id)

    async def _replace_expiring_sessions(self) -> None:
        """Spin up replacements for sessions approaching expiry."""
        draining = await self.get_draining_sessions()
        for s in draining:
            # Already being replaced? skip
            if s.status != SessionStatus.draining:
                continue
            # Check if a replacement is already in progress
            healthy_before = await self.get_healthy_sessions()
            # Spin new session to replace
            new_session = await self._spin_new_cpu_session()
            if new_session:
                # Terminate old one
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(
                    None, lambda: self.kaggle.terminate_kernel(s.kernel_id)
                )
                await self._remove_session(s.id)
                logger.info(
                    "Replaced expiring session %s with %s",
                    s.id,
                    new_session.id,
                )

    async def _remove_session(self, session_id: str) -> None:
        """Remove session from in-memory cache and DB."""
        self.sessions.pop(session_id, None)
        async with engine.begin() as conn:
            await conn.execute(
                DBSession.__table__.delete().where(DBSession.id == session_id)
            )

    async def health_check_cycle(self) -> None:
        """Run one cycle of health checks across all sessions."""
        healthy = await self.get_healthy_sessions()
        for s in healthy:
            try:
                async with aiohttp.ClientSession() as http_session:
                    endpoint = s.endpoint_url or f"http://localhost:{settings.vllm_port}/health"
                    async with http_session.get(
                        endpoint, timeout=aiohttp.ClientTimeout(total=5)
                    ) as resp:
                        if resp.status != 200:
                            raise aiohttp.ClientResponseError(
                                url=endpoint, status=resp.status, message="Health check failed"
                            )
                        # Update remaining time from kernel
                        await self.refresh_session(s.id)
            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                logger.warning("Session %s health check failed: %s", s.id, exc)
                # Mark as unhealthy and schedule replacement
                await self.mark_draining(s.id)

        # Replace any draining sessions
        await self._replace_expiring_sessions()

    async def run_heartbeat_loop(self) -> None:
        """Background task: run health checks every N seconds."""
        while True:
            try:
                await self.health_check_cycle()
            except Exception as exc:  # pylint: disable=broad-except
                logger.exception("Error in heartbeat loop: %s", exc)
            await asyncio.sleep(settings.health_check_interval_seconds)
