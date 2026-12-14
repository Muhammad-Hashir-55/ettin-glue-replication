"""Main API router that includes all feature sub-routers."""
from __future__ import annotations

from fastapi import APIRouter

from .comparison import router as comparison_router
from .inference import router as inference_router
from .game import router as game_router
from .explorer import router as explorer_router
from .artifacts import router as artifacts_router
from .dashboard import router as dashboard_router
from .viva import router as viva_router

api_router = APIRouter()

api_router.include_router(comparison_router, prefix="/comparison", tags=["comparison"])
api_router.include_router(inference_router, prefix="/inference", tags=["inference"])
api_router.include_router(game_router, prefix="/game", tags=["game"])
api_router.include_router(explorer_router, prefix="/explorer", tags=["explorer"])
api_router.include_router(artifacts_router, prefix="/artifacts", tags=["artifacts"])
api_router.include_router(dashboard_router)
api_router.include_router(viva_router, prefix="/viva", tags=["viva"])
