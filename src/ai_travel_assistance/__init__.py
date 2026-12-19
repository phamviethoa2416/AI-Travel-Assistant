from __future__ import annotations

__version__ = "0.1.0"


def main() -> None:
    import uvicorn

    uvicorn.run(
        "ai_travel_assistance.api.app:app",
        host="0.0.0.0",
        port=8080,
        reload=False,
    )
