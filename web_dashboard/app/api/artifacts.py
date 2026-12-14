"""Read-only, repository-scoped browsing for experiment artifacts."""
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from ..config import (
    CHECKPOINT_DIR, EPOCH_RESULTS_DIR, LOGS_DIR, PAPER_PDF, PROJECT_REPORT_PDF, PROJECT_ROOT,
    QUICK_CHECKPOINT_DIR, QUICK_RESULTS_DIR,
    REPORTS_DIR, RESULTS_DIR,
)

router = APIRouter()
ARTIFACT_DIRS = {
    "results": RESULTS_DIR,
    "quick_results": QUICK_RESULTS_DIR,
    "epoch_results": EPOCH_RESULTS_DIR,
    "reports": REPORTS_DIR,
    "logs": LOGS_DIR,
    "checkpoints": CHECKPOINT_DIR,
    "quick_checkpoints": QUICK_CHECKPOINT_DIR,
    "documents": PROJECT_ROOT,
}
ARTIFACT_FILES = {"documents": [PAPER_PDF, PROJECT_REPORT_PDF]}
VISIBLE_SUFFIXES = {".json", ".csv", ".md", ".tex", ".png", ".log", ".pdf", ".pt"}


def _files(kind: str) -> list[dict]:
    root = ARTIFACT_DIRS.get(kind)
    if root is None:
        raise HTTPException(status_code=404, detail="Unknown artifact category")
    if not root.is_dir():
        return []
    if kind in ARTIFACT_FILES:
        return sorted(
            [
                {
                    "path": path.name,
                    "name": path.name,
                    "suffix": path.suffix.lower(),
                    "size_bytes": path.stat().st_size,
                    "modified": path.stat().st_mtime,
                }
                for path in ARTIFACT_FILES[kind]
                if path.is_file()
            ],
            key=lambda item: item["path"].lower(),
        )
    found = []
    for path in root.rglob("*"):
        if not path.is_file() or path.name.startswith(".") or path.suffix.lower() not in VISIBLE_SUFFIXES:
            continue
        found.append({
            "path": path.relative_to(root).as_posix(),
            "name": path.name,
            "suffix": path.suffix.lower(),
            "size_bytes": path.stat().st_size,
            "modified": path.stat().st_mtime,
        })
    return sorted(found, key=lambda item: item["path"].lower())


@router.get("")
async def artifact_summary():
    """Summarize the actual configured artifact roots and file counts."""
    return {
        kind: {"directory": root.name, "exists": root.is_dir(), "files": len(_files(kind))}
        for kind, root in ARTIFACT_DIRS.items()
    }


@router.get("/{kind}")
async def artifact_list(kind: str):
    return {"kind": kind, "files": _files(kind)}


@router.get("/{kind}/file/{relative_path:path}")
async def artifact_file(kind: str, relative_path: str):
    root = ARTIFACT_DIRS.get(kind)
    if root is None:
        raise HTTPException(status_code=404, detail="Unknown artifact category")
    if kind in ARTIFACT_FILES:
        matches = [p.resolve() for p in ARTIFACT_FILES[kind] if p.name == relative_path]
        if len(matches) != 1 or not matches[0].is_file():
            raise HTTPException(status_code=404, detail="Artifact not found")
        candidate = matches[0]
    else:
        candidate = (root / relative_path).resolve()
        try:
            candidate.relative_to(root.resolve())
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="Artifact not found") from exc
    if not candidate.is_file() or candidate.suffix.lower() not in VISIBLE_SUFFIXES:
        raise HTTPException(status_code=404, detail="Artifact not found")
    disposition = "attachment" if candidate.suffix.lower() == ".pt" else "inline"
    return FileResponse(
        candidate,
        filename=candidate.name,
        content_disposition_type=disposition,
    )
