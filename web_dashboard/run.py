"""Run the dashboard from any working directory with ``python /path/to/run.py``."""
from __future__ import annotations

import uvicorn

from app.config import DEBUG, HOST, PORT, WEB_DASHBOARD_DIR


if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        app_dir=str(WEB_DASHBOARD_DIR),
        host=HOST,
        port=PORT,
        reload=DEBUG,
    )
