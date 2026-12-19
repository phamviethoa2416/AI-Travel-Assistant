from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Annotated
from typing import Any

from fastapi import Request, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from ai_travel_assistance.config import Settings, get_settings
from ai_travel_assistance.db.models import User
from ai_travel_assistance.domain.users.service import ROLE_ADMIN, resolve_session
from ai_travel_assistance.models.gateway import ModelGateway


def app_settings(request: Request) -> Settings:
    settings: Settings | None = getattr(request.app.state, "settings", None)
    return settings if settings is not None else get_settings()


async def db_session(request: Request) -> AsyncIterator[AsyncSession]:
    async with request.app.state.sessionmaker() as session:
        try:
            yield session
            if session.in_transaction():
                await session.commit()
        except Exception:
            await session.rollback()
            raise


SessionDep = Annotated[AsyncSession, Depends(db_session)]
SettingsDep = Annotated[Settings, Depends(app_settings)]


async def current_user(request: Request, session: SessionDep, settings: SettingsDep) -> User:
    token = request.cookies.get(settings.session_cookie_name)
    if not token:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Not authenticated")
    user = await resolve_session(session, token)
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Session expired or invalid")
    return user


CurrentUser = Annotated[User, Depends(current_user)]


async def admin(user: CurrentUser) -> User:
    if user.role.name != ROLE_ADMIN:
        raise HTTPException(status.HTTP_403_FORBIDDEN, detail="Admin privileges required")
    return user


AdminUser = Annotated[User, Depends(admin)]


def gateway(request: Request) -> ModelGateway:
    gw: ModelGateway | None = getattr(request.app.state, "gateway", None)
    if gw is None:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, detail="Gateway service unavailable"
        )
    return gw


GatewayDep = Annotated[ModelGateway, Depends(gateway)]


def agent(request: Request) -> Any:
    compiled = getattr(request.app.state, "agent", None)
    if compiled is None:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, detail="Agent service unavailable"
        )
    return compiled


AgentDep = Annotated[Any, Depends(agent)]
