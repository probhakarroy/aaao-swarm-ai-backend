"""Scheduler for AAAO Swarm AI.

24/7 continuous loop that:
- Ensures target number of CPU sessions are always alive
- Triggers ad-hoc GPU/TPU deployments from queue
- Logs all lifecycle events to database
- Manages session expiry recycling
"""

from __future__ import annotations

import asyncio
import logging
from typing import Dict, List, Optional

from sqlalchemy import select

from app.core.config import settings
from app.core.session_manager import SessionManager
from app.core.model_deployer import ModelDeployer
from app.db.models import Session as DBSession, SessionStatus, HardwareType, engine, Model
from app.core.kaggle_client import KaggleClient, KaggleClientError

logger = logging.getLogger("aaao.scheduler")


class Scheduler:
    """Main 24/7 scheduler loop for AAAO Swarm AI."""

    def __init__(
        self,
        kaggle_client: KaggleClient,
        session_manager: SessionManager,
        model_deployer: ModelDeployer,
    ) -> None:
        self.kaggle = kaggle_client
        self.session_mgr = session_manager
        self.model_deployer = model_deployer
        self.running = False

    async def start(self) -> None:
        """Start the 24/7 scheduler loop."""
        self.running = True
        logger.info("Starting AAAO Swarm AI scheduler (24/7 mode)")

        # Phase 1: Ensure target CPU session count
        await self.session_mgr.initialize()

        # Phase 2: Run continuous loop
        while self.running:
            try:
                await self._cycle()
            except Exception as exc:  # pylint: disable=broad-except
                logger.exception("Error in scheduler cycle: %s", exc)

            # Sleep until next cycle
            await asyncio.sleep(settings.health_check_interval_seconds)

    async def stop(self) -> None:
        """Stop the scheduler loop."""
        self.running = False
        logger.info("Stopping AAAO Swarm AI scheduler")

    async def _cycle(self) -> None:
        """Run one scheduler cycle."""
        # 1. Refresh all session remaining times
        for sid in list(self.session_mgr.sessions.keys()):
            await self.session_mgr.refresh_session(sid)

        # 2. Health check cycle
        await self.session_mgr.health_check_cycle()

        # 3. Ensure target CPU count
        healthy = await self.session_mgr.get_healthy_sessions()
        needed = settings.cpu_session_count - len(healthy)
        if needed > 0:
            logger.info("Need %d more healthy CPU sessions, have %d", needed, len(healthy))
            for _ in range(needed):
                await self.session_mgr._spin_new_cpu_session()

        # 4. Check for GPU/TPU deployment queue
        # (In a full impl, this would check a DB queue of pending GPU/TPU model deployments)
        # For now, we just log
        async with engine.begin() as conn:
            result = await conn.execute(select(Model).where(Model.recommended_hardware == "gpu"))
            gpu_models = result.scalars().all()
            if gpu_models and needed > 0:
                logger.debug("GPU/TPU models in registry: %d", len(gpu_models))

    async def trigger_gpu_tpu_deployment(
        self, model_id: str, hardware: str = "gpu"
    ) -> Optional[DBSession]:
        """Trigger an on-demand GPU/TPU deployment for a large model."""
        hardware_type = HardwareType(hardware)
        logger.info("Triggering %s deployment for model %s", hardware_type.value, model_id)
        return await self.model_deployer.deploy_model(
            session_id=f"gpu-{model_id}",
            model_id=model_id,
            hardware=hardware_type,
        )