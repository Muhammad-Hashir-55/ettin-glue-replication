"""Feature 4: Reproducibility Explorer API."""
from __future__ import annotations

from fastapi import APIRouter, Request, Query
from fastapi.responses import HTMLResponse, JSONResponse

from ..utils import get_all_runs_table, TASK_LABELS, MODEL_SIZES, GLUE_TASKS
from ..config import templates

router = APIRouter()


@router.get("", response_class=HTMLResponse)
async def explorer_page(request: Request):
    return templates.TemplateResponse(
        request,
        "explorer.html",
        {
            "runs": get_all_runs_table(),
            "model_sizes": MODEL_SIZES,
            "glue_tasks": GLUE_TASKS,
            "task_labels": TASK_LABELS,
        },
    )


@router.get("/data")
async def explorer_data(
    size: str | None = Query(None),
    task: str | None = Query(None),
    stage: str | None = Query(None),
    arch: str | None = Query(None),
    limit: int = Query(100),
):
    """JSON endpoint for all runs with optional filtering."""
    table = get_all_runs_table()

    if size:
        table = [r for r in table if r["size"] == size]
    if task:
        table = [r for r in table if r["task"] == task]
    if stage:
        table = [r for r in table if r["stage"] == stage]
    if arch:
        table = [r for r in table if r["arch"] == arch]

    # Sort by best_score descending
    table.sort(key=lambda r: (r["best_score"] or -1), reverse=True)

    return {"total": len(table), "runs": table[:limit]}


@router.get("/stats")
async def explorer_stats():
    """Get summary statistics for the explorer."""
    table = get_all_runs_table()
    if not table:
        return {"total_runs": 0}

    total = len(table)
    by_size = {}
    by_task = {}
    by_stage = {}
    best_scores = []

    for r in table:
        by_size[r["size"]] = by_size.get(r["size"], 0) + 1
        by_task[r["task"]] = by_task.get(r["task"], 0) + 1
        by_stage[r["stage"]] = by_stage.get(r["stage"], 0) + 1
        if r["best_score"] is not None:
            best_scores.append(r["best_score"])

    return {
        "total_runs": total,
        "by_size": by_size,
        "by_task": by_task,
        "by_stage": by_stage,
        "avg_best_score": round(sum(best_scores) / len(best_scores), 2) if best_scores else 0,
        "max_best_score": round(max(best_scores), 2) if best_scores else 0,
        "min_best_score": round(min(best_scores), 2) if best_scores else 0,
    }
