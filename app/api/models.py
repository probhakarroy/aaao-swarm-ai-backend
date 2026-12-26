"""Model registry API endpoints for AAAO Swarm AI.

Handles model listing, registry management, and deployment requests.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select

from ..db.models import Model, HardwareType, engine
from ..core.config import get_settings

router = APIRouter(tags=["models"])


@router.get("/models", response_model=dict, tags=["models"])
async def list_models():
    """List available models in the registry."""
    async with engine.begin() as conn:
        result = conn.exec(select(Model))
        models = result.scalars().all()

    output = []
    for m in models:
        output.append(
            {
                "id": m.id,
                "name": m.name,
                "size_category": m.size_category,
                "recommended_hardware": m.recommended_hardware,
                "quantization": m.quantization,
                "max_model_len": m.max_model_len,
                "is_custom": m.is_custom,
                "tags": m.tags,
                "description": m.description,
                "created_at": m.created_at.isoformat() if m.created_at else None,
            }
        )
    return {"models": output, "count": len(output)}


@router.post("/models/deploy", response_model=dict, tags=["models"])
async def deploy_model(
    model_id: str,
    hardware: str = "cpu",
):
    """Deploy a model to a GPU/TPU vLLM session (ad-hoc)."""
    from ..core.kaggle_client import KaggleClient
    from ..core.model_deployer import ModelDeployer

    kaggle = KaggleClient()
    deployer = ModelDeployer(kaggle)

    # Ensure DB model entry exists
    async with engine.begin() as conn:
        result = conn.exec(select(Model).where(Model.id == model_id))
        model = result.scalar_one_or_none()

    if not model:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model {model_id} not found in registry",
        )

    db_session = await deployer.deploy_model(
        session_id=f"deploy-{model_id}",
        model_id=model_id,
        hardware=HardwareType(hardware),
    )

    if not db_session:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Model deployment failed",
        )

    return {
        "message": "Model deployment initiated",
        "model_id": model_id,
        "hardware": hardware,
        "session_id": db_session.id,
        "endpoint": db_session.endpoint_url,
        "status": db_session.status.value,
    }