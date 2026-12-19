from __future__ import annotations

import logging
import re
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, AsyncExitStack
from typing import Any

from fastapi import FastAPI, Request, Response, status, HTTPException
from fastapi.responses import JSONResponse
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.types import Checkpointer
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ai_travel_assistance import __version__
from ai_travel_assistance.api.routers import auth, admin, conversations
from ai_travel_assistance.config import get_settings, Settings
from ai_travel_assistance.db.session import create_engine, create_sessionmaker
from ai_travel_assistance.domain.conversations.service import SYSTEM_PROMPT
from ai_travel_assistance.domain.users.service import SlidingWindowRateLimiter
from ai_travel_assistance.models.gateway import ModelGateway
from ai_travel_assistance.models.policies.budget import BudgetGuard, SqlLedger
from ai_travel_assistance.models.policies.outbound import OutboundPolicy
from ai_travel_assistance.models.registry import load_models_config, load_routing

logger = logging.getLogger("ai_travel_assistance.api")

_SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _extract_request_id(header_value: str | None) -> str:
    if header_value and _SAFE_REQUEST_ID_RE.match(header_value):
        return header_value
    return uuid.uuid4().hex


def build_gateway(settings: Settings, sessionmaker: async_sessionmaker[AsyncSession]) -> ModelGateway:
    settings.validate_gateway_configs()
    models = load_models_config(settings.models_config)
    return ModelGateway(
        models,
        load_routing(settings.routing_config, models),
        OutboundPolicy.from_file(settings.policy_config),
        BudgetGuard(
            SqlLedger(sessionmaker),
            currency=settings.budget_currency,
            soft_cap=settings.budget_monthly_soft_cap,
            hard_cap=settings.budget_monthly_hard_cap,
            per_request_max=settings.budget_per_request_max,
        ),
        history_limit=settings.history_limit,
        model_call_limit=settings.model_call_limit,
    )


async def open_postgres_checkpointer(settings: Settings, stack: AsyncExitStack) -> AsyncPostgresSaver:
    pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
        conninfo=settings.checkpointer_connection_info,
        max_size=settings.checkpointer_pool_size,
        kwargs={"autocommit": True, "row_factory": dict_row, "prepare_threshold": 0},
        open=False,
    )
    await pool.open()
    stack.push_async_callback(pool.close)

    saver = AsyncPostgresSaver(pool, serde=JsonPlusSerializer(allowed_msgpack_modules=None))
    if settings.checkpointer_setup:
        await saver.setup()
    return saver


def create_app(
        settings: Settings | None = None,
        *,
        with_gateway: bool | None = None,
        gateway: ModelGateway | None = None,
        checkpointer: Checkpointer = None,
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

        async with AsyncExitStack() as stack:
            enabled = resolved_settings.gateway_enabled if with_gateway is None else with_gateway
            gw = gateway
            if gw is None and enabled:
                gw = build_gateway(resolved_settings, app.state.sessionmaker)
            app.state.gateway = gw
            app.state.agent = None
            if gw is not None:
                saver = checkpointer
                if saver is None:
                    saver = await open_postgres_checkpointer(resolved_settings, stack)
                app.state.agent = gw.build_agent(system_prompt=SYSTEM_PROMPT, checkpointer=saver)
            try:
                yield
            finally:
                if gw is not None:
                    await gw.aclose()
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
