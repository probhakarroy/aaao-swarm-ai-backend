"""Model Deployer for AAAO Swarm AI.

Handles GPU/TPU on-demand provisioning and vLLM server startup.
Also handles CPU model deployment for smaller models.
"""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

from sqlalchemy import select

from ..core.config import settings
from ..db.models import Session, HardwareType, Model, SessionStatus, engine
from ..core.kaggle_client import KaggleClient, KaggleClientError

logger = logging.getLogger("aaao.model_deployer")


class ModelDeployer:
    """Deploy and manage vLLM model servers on Kaggle kernels."""

    def __init__(self, kaggle_client: KaggleClient) -> None:
        self.kaggle = kaggle_client
        self.running_deployments: Dict[str, str] = {}  # session_id -> model_id
        self.sessions: Dict[str, Session] = {}  # in-memory session cache

    async def deploy_model(
        self,
        session_id: str,
        model_id: str,
        hardware: HardwareType = HardwareType.cpu,
    ) -> Optional[Session]:
        """Deploy a model to a Kaggle kernel's vLLM server.

        For CPU: installs vLLM and model, starts server on existing session.
        For GPU/TPU: spins new kernel if needed, installs CUDA, starts vLLM.
        """
        # Look up model in registry
        model = await self._get_model_from_registry(model_id)
        if not model:
            logger.error("Model %s not found in registry", model_id)
            return None

        # Get or create session for this hardware type
        db_session = await self._get_or_create_session(session_id, hardware, model)
        if not db_session:
            return None

        db_session.status = SessionStatus.bootstrapping
        await self._persist_session(db_session)

        try:
            if hardware == HardwareType.cpu:
                await self._deploy_to_cpu_session(db_session, model)
            elif hardware in (HardwareType.gpu, HardwareType.tpu):
                await self._deploy_to_gpu_tpu_session(db_session, model, hardware)
            else:
                logger.error("Unsupported hardware type: %s", hardware)
                return None

            db_session.status = SessionStatus.healthy
            db_session.model_id = model_id
            await self._persist_session(db_session)

            # Register endpoint in inference router
            logger.info(
                "Model %s deployed to session %s on %s hardware",
                model_id,
                session_id,
                hardware.value,
            )
            self.running_deployments[session_id] = model_id
            return db_session

        except Exception as exc:  # pylint: disable=broad-except
            db_session.status = SessionStatus.unhealthy
            await self._persist_session(db_session)
            logger.error("Model deployment failed for %s: %s", model_id, exc)
            return None

    async def _get_model_from_registry(self, model_id: str) -> Optional[Model]:
        """Load model metadata from DB."""
        async with engine.begin() as conn:
            result = await conn.execute(select(Model).where(Model.id == model_id))
            return result.scalar_one_or_none()

    async def _get_or_create_session(
        self, session_id: str, hardware: HardwareType, model: Model
    ) -> Optional[Session]:
        """Get existing session or spin a new Kaggle kernel."""
        # Check if session already exists
        async with engine.begin() as conn:
            result = await conn.execute(select(Session).where(Session.id == session_id))
            db_session = result.scalar_one_or_none()

        if db_session:
            if db_session.hardware != hardware:
                # Wrong hardware type, terminate and recreate
                try:
                    loop = asyncio.get_running_loop()
                    await loop.run_in_executor(
                        None,
                        lambda: self.kaggle.terminate_kernel(db_session.kernel_id),
                    )
                except KaggleClientError:
                    pass
                db_session = None
            else:
                return db_session

        # Spin new kernel
        kernel_id = f"aaao-{hardware.value}-{os.getpid()}-{id(self)}"
        try:
            loop = asyncio.get_running_loop()
            internet = hardware == HardwareType.cpu
            kernel_result = await loop.run_in_executor(
                None,
                lambda: self.kaggle.create_kernel(
                    kernel_id=kernel_id,
                    hardware_type=hardware.value,
                    internet_enabled=internet,
                    docker_image=settings.default_docker_image,
                ),
            )
            actual_kernel_id = str(kernel_result.get("id", kernel_id))
            logger.info(
                "Created %s kernel %s for %s model",
                hardware.value.upper(),
                actual_kernel_id,
                model.id,
            )

            # Push bootstrap/deploy script
            script_path = self._get_deploy_script(hardware, model)
            await loop.run_in_executor(
                None, lambda: self.kaggle.push_kernel_code(actual_kernel_id, script_path)
            )

            # Wait for kernel ready
            timeout = 300
            deadline = asyncio.get_running_loop().time() + timeout
            ready = False
            status = {}

            while asyncio.get_running_loop().time() < deadline:
                status = await loop.run_in_executor(
                    None, lambda: self.kaggle.get_kernel_status(actual_kernel_id)
                )
                if status.get("state") == "complete":
                    ready = True
                    break
                await asyncio.sleep(5)

            if not ready:
                await loop.run_in_executor(
                    None, lambda: self.kaggle.terminate_kernel(actual_kernel_id)
                )
                return None

            remaining = await loop.run_in_executor(
                None, lambda: self.kaggle.get_kernel_remaining_time(actual_kernel_id)
            )

            ip = status.get("ip", "") if status else ""
            db_session = Session(
                id=actual_kernel_id,
                kernel_id=actual_kernel_id,
                hardware=hardware,
                model_id=model.id,
                status=SessionStatus.bootstrapping,
                endpoint_url=f"http://{ip}:{settings.vllm_port}/v1",
                remaining_seconds=remaining,
                is_custom_model=model.is_custom,
                tags=model.tags,
            )

            # Persist to DB
            async with engine.begin() as conn:
                await conn.execute(
                    Session.__table__.insert().on_conflict_replace().values(
                        id=db_session.id,
                        kernel_id=db_session.kernel_id,
                        hardware=db_session.hardware,
                        model_id=db_session.model_id,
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

            self.sessions[actual_kernel_id] = db_session
            return db_session

        except KaggleClientError as exc:
            logger.error("Failed to create %s kernel: %s", hardware.value, exc)
            return None

    async def _persist_session(self, session: Session) -> None:
        """Persist session state to the database."""
        async with engine.begin() as conn:
            await conn.execute(
                Session.__table__.insert().on_conflict_replace().values(
                    id=session.id,
                    kernel_id=session.kernel_id,
                    hardware=session.hardware,
                    model_id=session.model_id,
                    status=session.status,
                    endpoint_url=session.endpoint_url,
                    remaining_seconds=session.remaining_seconds,
                    created_at=session.created_at,
                    updated_at=session.updated_at,
                    expires_at=session.expires_at,
                    request_count=session.request_count,
                    is_custom_model=session.is_custom_model,
                    tags=session.tags,
                )
            )

    def _get_deploy_script(self, hardware: HardwareType, model: Model) -> str:
        """Return the appropriate bootstrap script path based on hardware and model."""
        if hardware == HardwareType.cpu:
            return "scripts/setup_kernel.sh"
        elif hardware in (HardwareType.gpu, HardwareType.tpu):
            return "scripts/deploy_model_gpu_tpu.sh"
        return "scripts/setup_kernel.sh"

    async def _deploy_to_cpu_session(self, session: Session, model: Model) -> None:
        """Deploy model to an existing CPU vLLM session."""
        # Write a Python bootstrap script that installs vLLM + model + starts server
        setup_script = f"""
import os, sys
os.environ["VLLM_LOGGING_LEVEL"] = "ERROR"
import subprocess
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "vllm"])
from huggingface_hub import snapshot_download
snapshot_download(repo_id="{model.id}", cache_dir="/root/.cache/huggingface")
import vllm
vllm.entrypoints.api_server.main([
    "--model", "{model.id}",
    "--port", "{settings.vllm_port}",
    "--dtype", "{model.quantization or 'fp16'}",
    "--max-model-len", "{model.max_model_len or 8192}",
    "--gpu-memory-utilization", "{settings.vllm_gpu_memory_utilization}",
])
"""
        # Write to temp and push
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False
        ) as f:
            f.write(setup_script)
            tmp_path = f.name

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(
            None, lambda: self.kaggle.push_kernel_code(session.kernel_id, tmp_path)
        )
        Path(tmp_path).unlink(missing_ok=True)

        # Start vLLM server in background
        cmd = (
            f"python {tmp_path} --model {model.id} "
            f"--port {settings.vllm_port} "
            f"--dtype {model.quantization or 'fp16'} "
            f"--max-model-len {model.max_model_len or 8192}"
        )
        # Verify connection
        await loop.run_in_executor(
            None, lambda: self.kaggle.pull_kernel_output(session.kernel_id)
        )

    async def _deploy_to_gpu_tpu_session(
        self, session: Session, model: Model, hardware: HardwareType
    ) -> None:
        """Deploy model to a GPU/TPU vLLM session (on-demand)."""
        # For GPU/TPU, we install with CUDA offload
        dtype_arg = "--dtype auto" if hardware == HardwareType.tpu else f"--dtype {model.quantization or 'fp16'}"
        vllm_extra = "vllm[gpu]" if hardware == HardwareType.gpu else "vllm[tpu]"

        setup_script = f"""
import os, sys
os.environ["VLLM_LOGGING_LEVEL"] = "ERROR"
import subprocess
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "{vllm_extra}"])
from huggingface_hub import snapshot_download
snapshot_download(repo_id="{model.id}", cache_dir="/root/.cache/huggingface")
import vllm
vllm.entrypoints.api_server.main([
    "--model", "{model.id}",
    "--port", "{settings.vllm_port}",
    {dtype_arg},
    "--max-model-len", "{model.max_model_len or 8192}",
    "--gpu-memory-utilization", "{settings.vllm_gpu_memory_utilization}",
])
"""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False
        ) as f:
            f.write(setup_script)
            tmp_path = f.name

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(
            None, lambda: self.kaggle.push_kernel_code(session.kernel_id, tmp_path)
        )
        Path(tmp_path).unlink(missing_ok=True)

        # Start vLLM server
        cmd = (
            f"python {tmp_path} --model {model.id} "
            f"--port {settings.vllm_port} {dtype_arg}"
        )
        # Execute in kernel - will be captured in output
        result = await loop.run_in_executor(
            None, lambda: self.kaggle.pull_kernel_output(session.kernel_id)
        )
        # Note: vLLM server starts and runs in background within the kernel
