"""Absolute, launch-directory-independent paths and application settings."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi.templating import Jinja2Templates

WEB_DASHBOARD_DIR = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = WEB_DASHBOARD_DIR.parent

# Always load this dashboard's own environment file. Existing shell variables win.
load_dotenv(WEB_DASHBOARD_DIR / ".env", override=False)


def _path_setting(name: str, default: Path, relative_to: Path = REPOSITORY_ROOT) -> Path:
    """Read a path setting; relative values are rooted at the repository root."""
    value = os.getenv(name)
    if not value:
        return default.resolve()
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = relative_to / path
    return path.resolve()


PROJECT_ROOT = _path_setting("ETTIN_GLUE_ROOT", REPOSITORY_ROOT)
RESULTS_DIR = _path_setting("ETTIN_RESULTS_DIR", PROJECT_ROOT / "results", PROJECT_ROOT)
QUICK_RESULTS_DIR = _path_setting("ETTIN_QUICK_RESULTS_DIR", PROJECT_ROOT / "results_quick", PROJECT_ROOT)
EPOCH_RESULTS_DIR = _path_setting("ETTIN_EPOCH_RESULTS_DIR", PROJECT_ROOT / "results_ep2", PROJECT_ROOT)
REPORTS_DIR = _path_setting("ETTIN_REPORTS_DIR", PROJECT_ROOT / "reports", PROJECT_ROOT)
LOGS_DIR = _path_setting("ETTIN_LOGS_DIR", PROJECT_ROOT / "logs", PROJECT_ROOT)
CHECKPOINT_DIR = _path_setting("ETTIN_CHECKPOINT_DIR", PROJECT_ROOT / "checkpoints", PROJECT_ROOT)
QUICK_CHECKPOINT_DIR = _path_setting(
    "ETTIN_QUICK_CHECKPOINT_DIR", PROJECT_ROOT / "checkpoints_quick", PROJECT_ROOT
)
PAPER_PDF = _path_setting("ETTIN_PAPER_PDF", PROJECT_ROOT / "2507.11412v2.pdf", PROJECT_ROOT)
PROJECT_REPORT_PDF = _path_setting(
    "ETTIN_PROJECT_REPORT_PDF", PROJECT_ROOT / "Ettin_GLUE_Replication_Report.pdf", PROJECT_ROOT
)

APP_TITLE = "Ettin GLUE Replication Dashboard"
APP_DESCRIPTION = (
    "Explore the Ettin GLUE replication results for 17M, 32M, and 68M models."
)

MODEL_SIZES = ["17m", "32m", "68m"]
GLUE_TASKS = ["cola", "sst2", "mrpc", "stsb", "qqp", "mnli", "qnli", "rte"]
PAPER_TASK_ORDER = list(GLUE_TASKS)

PAPER_ENCODER_GLUE = {
    "17m": {"cola": 43.9, "sst2": 91.2, "mrpc": 86.0, "stsb": 87.2, "qqp": 89.8, "mnli": 79.5, "qnli": 87.3, "rte": 69.0, "avg": 79.2},
    "32m": {"cola": 57.4, "sst2": 92.0, "mrpc": 89.7, "stsb": 89.5, "qqp": 91.0, "mnli": 83.4, "qnli": 90.7, "rte": 74.7, "avg": 83.5},
    "68m": {"cola": 64.8, "sst2": 94.4, "mrpc": 92.2, "stsb": 91.1, "qqp": 91.9, "mnli": 87.0, "qnli": 92.9, "rte": 83.8, "avg": 87.2},
}
PAPER_MNLI = {
    "encoder": {"17m": 79.5, "32m": 83.4, "68m": 87.0},
    "decoder": {"17m": 77.6, "32m": 80.4, "68m": 83.9},
}

HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))
DEBUG = os.getenv("DEBUG", "false").strip().lower() in {"1", "true", "yes", "on"}

templates = Jinja2Templates(directory=str(WEB_DASHBOARD_DIR / "templates"))
