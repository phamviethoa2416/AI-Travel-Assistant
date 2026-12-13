from __future__ import annotations

import logging
import re
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response, status, HTTPException
from fastapi.responses import JSONResponse
from sqlalchemy import text, create_engine

from ai_travel_assistance import __version__
from ai_travel_assistance.api.routers import auth, admin
from ai_travel_assistance.config import get_settings, Settings
from ai_travel_assistance.db.session import create_sessionmaker
from ai_travel_assistance.domain import conversations

logger = logging.getLogger("ai_travel_assistance.api")

_SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _extract_request_id(header_value: str | None) -> str:
    if header_value and _SAFE_REQUEST_ID_RE.match(header_value):
        return header_value
    return uuid.uuid4().hex


def create_app(
        settings: Settings | None = None,
        *,
        with_gateway: bool = False,
        gateway: ModelGateway | None = None,
) -> FastAPI:
    resolved_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = resolved_settings
        engine = create_engine(
            str(resolved_settings.database_url),
            echo=resolved_settings.env == "development",
        )
        app.state.engine = engine
        app.state.sessionmaker = create_sessionmaker(engine)
        app.state.login_limiter = SlidingWindowRateLimiter(
            max_attempts=resolved_settings.login_max_attempts,
            window_seconds=resolved_settings.login_window_seconds,
        )

        if gateway is not None:
            app.state.gateway = gateway
        elif with_gateway:
            resolved_settings.validate_gateway_configs()
            logger.warning(
                "with_gateway=True was requested, but no concrete ModelGateway implementation "
                "is wired yet; gateway endpoints will return 503."
            )
            app.state.gateway = None
        else:
            app.state.gateway = None

        try:
            yield
        finally:
            await engine.dispose()

    app = FastAPI(
        title="AI Travel Assistant API",
        version=__version__,
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def request_id(
            request: Request,
            call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        rid = _extract_request_id(request.headers.get("x-request-id"))
        try:
            response = await call_next(request)
        except Exception:
            logger.exception("Unhandled exception, request_id=%s", rid)
            response = JSONResponse(
                {"detail": "Internal server error", "request_id": rid},
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )
        response.headers["x-request-id"] = rid
        response.headers["x-content-type-options"] = "nosniff"
        response.headers["referrer-policy"] = "no-referrer"
        return response

    @app.get("/api/v1/health", tags=["ops"])
    async def health(request: Request) -> dict[str, str]:
        try:
            async with request.app.state.sessionmaker() as session:
                await session.execute(text("SELECT 1"))
        except Exception as exc:
            logger.exception("Database healthcheck failed")
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Database unavailable",
            ) from exc
        return {"status": "ok", "version": __version__}

    for router in (auth.router, conversations.router, admin.router):
        app.include_router(router, prefix="/api/v1")

    return app


app = create_app()
