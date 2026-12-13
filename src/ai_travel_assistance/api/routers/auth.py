from __future__ import annotations

from fastapi import APIRouter, Request, Response, status, HTTPException

from ai_travel_assistance.api.deps import SessionDep, SettingsDep, CurrentUser
from ai_travel_assistance.api.models import User, Login
from ai_travel_assistance.domain.users.service import (
    revoke_session,
    authenticate,
    AuthenticationError,
    RateLimitExceededError
)

router = APIRouter(tags=["auth"])


@router.post("/auth/login", response_model=User)
async def login(
        body: Login,
        request: Request,
        response: Response,
        session: SessionDep,
        settings: SettingsDep,
) -> User:
    limiter = request.app.state.login_limiter
    ip = request.client.host if request.client else "unknown"
    key = f"{ip}|{body.email}"

    try:
        limiter.check(key)
    except RateLimitExceededError as exc:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
            headers={"Retry-After": str(exc.retry_after)},
        ) from exc

    try:
        issued = await authenticate(
            session,
            email=body.email,
            password=body.password,
            ttl_hours=settings.session_ttl_hours,
            user_agent=request.headers.get("user-agent"),
            ip_address=ip,
        )
    except AuthenticationError as exc:
        limiter.record_failure(key)
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
        ) from exc

    limiter.reset(key)
    response.set_cookie(
        settings.session_cookie_name,
        issued.token,
        max_age=settings.session_ttl_hours * 3600,
        httponly=True,
        secure=settings.cookie_secure,
        samesite="strict",
        path="/",
    )
    return User.model_validate(issued.user)


@router.post("/auth/logout", status_code=status.HTTP_204_NO_CONTENT)
async def logout(
        request: Request,
        response: Response,
        session: SessionDep,
        settings: SettingsDep,
) -> None:
    token = request.cookies.get(settings.session_cookie_name)
    if token:
        await revoke_session(session, token)
    response.delete_cookie(
        settings.session_cookie_name,
        path="/",
        httponly=True,
        secure=settings.cookie_secure,
        samesite="strict",
    )


@router.get("/me", response_model=User)
async def me(user: CurrentUser) -> User:
    return User.model_validate(user)
