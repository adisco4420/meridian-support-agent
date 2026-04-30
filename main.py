"""Entry point — run with: uv run python main.py  OR  uvicorn main:app"""

import uvicorn
from api.app import app  # noqa: F401 — re-exported for uvicorn

if __name__ == "__main__":
    from config import settings
    uvicorn.run(
        "main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=not settings.is_production,
        log_level="info",
    )
