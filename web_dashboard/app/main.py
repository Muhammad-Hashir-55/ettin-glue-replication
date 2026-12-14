"""FastAPI application entry point for the Ettin GLUE Replication Dashboard."""
from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from .api.game import _game_sessions, _generate_round
from .api.routes import api_router
from .config import (
    APP_TITLE, APP_DESCRIPTION, DEBUG, WEB_DASHBOARD_DIR, templates,
    MODEL_SIZES, GLUE_TASKS,
)
from .utils import get_all_runs_table, get_comparison_data, TASK_LABELS

app = FastAPI(
    title=APP_TITLE,
    description=APP_DESCRIPTION,
    version="1.0.0",
    debug=DEBUG,
)

# Mount static files
app.mount(
    "/static",
    StaticFiles(directory=str(WEB_DASHBOARD_DIR / "static")),
    name="static",
)

# Include API routes
app.include_router(api_router, prefix="/api")


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Home page - dashboard overview."""
    return templates.TemplateResponse(request, "index.html", {"active_page": "home"})


@app.get("/results", response_class=HTMLResponse)
async def results_page(request: Request):
    return templates.TemplateResponse(request, "results.html", {"active_page": "results"})


@app.get("/reports", response_class=HTMLResponse)
async def reports_page(request: Request):
    return templates.TemplateResponse(request, "reports.html", {"active_page": "reports"})


@app.get("/comparison", response_class=HTMLResponse)
async def comparison_page(request: Request):
    """Model comparison dashboard page."""
    data = get_comparison_data()
    return templates.TemplateResponse(
        request,
        "comparison.html",
        {"models": data["models"], "task_labels": TASK_LABELS, "active_page": "comparison"},
    )


@app.get("/inference", response_class=HTMLResponse)
async def inference_page(request: Request):
    """Interactive 'Try the Model' page."""
    return templates.TemplateResponse(
        request,
        "inference.html",
        {"model_sizes": MODEL_SIZES, "glue_tasks": GLUE_TASKS, "task_labels": TASK_LABELS, "active_page": "inference"},
    )


@app.get("/game", response_class=HTMLResponse)
async def game_page(request: Request):
    """'Beat the Paper' game page."""
    session_id = request.cookies.get("session_id", "default")
    if session_id not in _game_sessions:
        _game_sessions[session_id] = {"score": 0, "rounds": 0, "history": []}
    current_round = _generate_round(session_id)
    session = _game_sessions[session_id]
    return templates.TemplateResponse(
        request,
        "game.html",
        {
            "current_round": current_round,
            "game_score": session["score"],
            "game_rounds": session["rounds"],
            "game_history": session["history"],
            "active_page": "game",
        },
    )


@app.get("/explorer", response_class=HTMLResponse)
async def explorer_page(request: Request):
    """Reproducibility explorer page."""
    return templates.TemplateResponse(
        request,
        "explorer.html",
        {
            "runs": get_all_runs_table(),
            "model_sizes": MODEL_SIZES,
            "glue_tasks": GLUE_TASKS,
            "task_labels": TASK_LABELS,
            "active_page": "explorer",
        },
    )


@app.get("/artifacts", response_class=HTMLResponse)
async def artifacts_page(request: Request):
    """Browse the live nested results, report snapshots, and run logs."""
    return templates.TemplateResponse(request, "artifacts.html", {"active_page": "artifacts"})


@app.get("/viva", response_class=HTMLResponse)
async def viva_page(request: Request):
    """Interactive evidence for viva error analysis and preprocessing questions."""
    return templates.TemplateResponse(
        request,
        "viva.html",
        {"active_page": "viva", "model_sizes": MODEL_SIZES},
    )
