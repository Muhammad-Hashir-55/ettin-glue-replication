"""Dashboard summaries for the live experiment, report, log, and checkpoint artifacts."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException

from ..config import (
    CHECKPOINT_DIR, EPOCH_RESULTS_DIR, LOGS_DIR, QUICK_CHECKPOINT_DIR,
    QUICK_RESULTS_DIR, REPORTS_DIR,
)
from ..utils import get_comparison_data, get_mnli_encoder_decoder, load_all_runs

router = APIRouter(prefix="/dashboard", tags=["dashboard"])
FIGURE_NAMES = [
    "ours_vs_paper.png",
    "learning_curves.png",
    "lr_sensitivity.png",
    "mnli_enc_vs_dec.png",
]


def _checkpoint_items(root: Path, group: str) -> list[dict]:
    entries = []
    if not root.is_dir():
        return entries
    for model_dir in sorted(root.glob("encoder-*")):
        weights = model_dir / "mnli_best.pt"
        metadata_file = model_dir / "mnli_best.json"
        if not weights.is_file():
            continue
        try:
            metadata = json.loads(metadata_file.read_text()) if metadata_file.is_file() else {}
        except (OSError, json.JSONDecodeError):
            metadata = {}
        entries.append({
            "group": group,
            "model": model_dir.name,
            "file": weights.name,
            "artifact_path": f"{model_dir.name}/{weights.name}",
            "artifact_category": "checkpoints" if group == "standard" else "quick_checkpoints",
            "size_bytes": weights.stat().st_size,
            "metadata": metadata,
            "metadata_file": metadata_file.name if metadata_file.is_file() else None,
        })
    return entries


@router.get("/summary")
async def dashboard_summary(convention: str = "modernbert"):
    runs = load_all_runs()
    groups: dict[str, dict] = {}
    for row in runs:
        key = f"{row['arch']}-{row['size']}"
        item = groups.setdefault(key, {"arch": row["arch"], "size": row["size"], "sweep": 0, "seeds": 0, "minutes": 0.0, "tasks": set()})
        item[row["stage"]] = item.get(row["stage"], 0) + 1
        item["minutes"] += row["train_seconds"] / 60
        item["tasks"].add(row["task"])
    for item in groups.values():
        item["tasks"] = sorted(item["tasks"])
        item["minutes"] = round(item["minutes"], 1)

    def run_count(root: Path) -> int:
        return sum(1 for _ in root.glob("*/*/*/*/result.json")) if root.is_dir() else 0

    master_log = LOGS_DIR / "run_all.log"
    log_text = master_log.read_text(errors="replace") if master_log.is_file() else ""
    last_start = log_text.rfind("run_all.sh started")
    latest_run_log = log_text[last_start:] if last_start >= 0 else log_text
    completed = "ALL STAGES FINISHED" in latest_run_log
    checkpoints = _checkpoint_items(CHECKPOINT_DIR, "standard") + _checkpoint_items(QUICK_CHECKPOINT_DIR, "quick")
    return {
        "project": {
            "runs": len(runs),
            "training_hours": round(sum(r["train_seconds"] for r in runs) / 3600, 1),
            "models": len(groups),
            "tasks": 8,
            "run_all_complete": completed,
            "run_all_last_line": next((line for line in reversed(log_text.splitlines()) if line.strip()), None),
        },
        "run_groups": sorted(groups.values(), key=lambda x: (x["arch"], x["size"])),
        "side_experiments": {
            "quick_runs": run_count(QUICK_RESULTS_DIR),
            "epoch_test_runs": run_count(EPOCH_RESULTS_DIR),
        },
        "comparison": get_comparison_data(convention),
        "convention": convention,
        "mnli_encoder_decoder": get_mnli_encoder_decoder(),
        "checkpoints": checkpoints,
        "checkpoint_bytes": sum(c["size_bytes"] for c in checkpoints),
        "report_snapshots": sorted(p.name for p in REPORTS_DIR.iterdir() if p.is_dir()) if REPORTS_DIR.is_dir() else [],
    }


@router.get("/reports/{snapshot}")
async def report_snapshot(snapshot: str):
    if not snapshot or "/" in snapshot or "\\" in snapshot or snapshot.startswith("."):
        raise HTTPException(status_code=404, detail="Report snapshot not found")
    root = (REPORTS_DIR / snapshot).resolve()
    try:
        root.relative_to(REPORTS_DIR.resolve())
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Report snapshot not found") from exc
    if not root.is_dir():
        raise HTTPException(status_code=404, detail="Report snapshot not found")
    markdown = root / "tables.md"
    return {
        "snapshot": snapshot,
        "markdown": markdown.read_text(errors="replace") if markdown.is_file() else "No tables.md in this snapshot.",
        "figures": [
            {"name": name, "path": f"{snapshot}/{name}"}
            for name in FIGURE_NAMES
            if (root / name).is_file()
        ],
    }
