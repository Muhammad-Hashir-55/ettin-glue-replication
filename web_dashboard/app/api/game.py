"""Feature 3: 'Beat the Paper' Game API."""
from __future__ import annotations

import random
from fastapi import APIRouter, Request, Form
from fastapi.responses import HTMLResponse, JSONResponse

from ..utils import get_comparison_data, TASK_LABELS, MODEL_SIZES, GLUE_TASKS
from ..config import templates

router = APIRouter()

# In-memory game state (per session would be better, but simple for demo)
_game_sessions: dict[str, dict] = {}


def _generate_round(session_id: str, retries: int = 0) -> dict:
    """Generate a new game round: pick a random task and two model sizes."""
    data = get_comparison_data()
    task = random.choice(GLUE_TASKS)
    size_a, size_b = random.sample(MODEL_SIZES, 2)

    # Find scores for this task
    def get_score(size_val: str) -> float | None:
        for m in data["models"]:
            if m["size"] == size_val:
                for t in m["tasks"]:
                    if t["task"] == task:
                        if t["ours_seed_mean"] is not None:
                            return t["ours_seed_mean"]
                        return t["ours_best_sweep"]
        return None

    score_a = get_score(size_a)
    score_b = get_score(size_b)

    if score_a is None or score_b is None:
        if retries < 2:
            return _generate_round(session_id, retries=retries + 1)
        # Last resort: return a minimal round
        return {
            "task": task,
            "task_label": TASK_LABELS.get(task, task),
            "size_a": size_a,
            "size_b": size_b,
            "score_a": 0.0,
            "score_b": 0.0,
            "winner": "A",
        }

    winner = "A" if score_a > score_b else "B"

    round_data = {
        "task": task,
        "task_label": TASK_LABELS.get(task, task),
        "size_a": size_a,
        "size_b": size_b,
        "score_a": round(score_a, 2),
        "score_b": round(score_b, 2),
        "winner": winner,
    }

    if session_id not in _game_sessions:
        _game_sessions[session_id] = {"score": 0, "rounds": 0, "history": [], "retries": retries}
    _game_sessions[session_id]["current"] = round_data
    return round_data
@router.get("", response_class=HTMLResponse)
async def game_page(request: Request):
    session_id = request.cookies.get("session_id", "default")
    if session_id not in _game_sessions:
        _game_sessions[session_id] = {"score": 0, "rounds": 0, "history": []}
    session = _game_sessions[session_id]
    round_data = _generate_round(session_id)
    return templates.TemplateResponse(
        request,
        "game.html",
        {
            "current_round": round_data,
            "game_score": session["score"],
            "game_rounds": session["rounds"],
            "game_history": session["history"],
        },
    )


@router.post("/guess")
async def make_guess(session_id: str = Form(...), guess: str = Form(...)):
    """Submit a guess: 'A' or 'B'."""
    if session_id not in _game_sessions:
        return JSONResponse({"error": "No active session"}, status_code=400)

    session = _game_sessions[session_id]
    current = session.get("current")
    if not current:
        return JSONResponse({"error": "No active round"}, status_code=400)

    correct = guess == current["winner"]
    session["rounds"] += 1
    if correct:
        session["score"] += 1
    session["history"].append({
        "task": current["task_label"],
        "size_a": current["size_a"],
        "size_b": current["size_b"],
        "score_a": current["score_a"],
        "score_b": current["score_b"],
        "winner": current["winner"],
        "guess": guess,
        "correct": correct,
    })

    # Generate next round
    next_round = _generate_round(session_id)

    return JSONResponse({
        "correct": correct,
        "winner": current["winner"],
        "score": session["score"],
        "rounds": session["rounds"],
        "next_round": next_round,
    })


@router.get("/state")
async def game_state(session_id: str = "default"):
    """Get current game state."""
    if session_id not in _game_sessions:
        return JSONResponse({"score": 0, "rounds": 0, "history": []})
    return _game_sessions[session_id]
