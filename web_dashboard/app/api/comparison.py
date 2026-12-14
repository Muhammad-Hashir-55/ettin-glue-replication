"""Feature 1: Model Comparison Dashboard API."""
from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from ..utils import get_comparison_data, get_mnli_encoder_decoder, TASK_LABELS
from ..config import templates

router = APIRouter()


@router.get("", response_class=HTMLResponse)
async def comparison_page(request: Request):
    data = get_comparison_data()
    mnli = get_mnli_encoder_decoder()
    return templates.TemplateResponse(
        request,
        "comparison.html",
        {
            "models": data["models"],
            "mnli": mnli,
            "task_labels": TASK_LABELS,
        },
    )


@router.get("/data")
async def comparison_data():
    """JSON endpoint for comparison data."""
    return get_comparison_data()


@router.get("/mnli")
async def mnli_data():
    """JSON endpoint for MNLI encoder vs decoder data."""
    return get_mnli_encoder_decoder()