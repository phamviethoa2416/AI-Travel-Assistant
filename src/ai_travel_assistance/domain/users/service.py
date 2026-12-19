from __future__ import annotations

import asyncio
import math
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import timedelta

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from ai_travel_assistance.db.base import utcnow
from ai_travel_assistance.db.models import Role, User, UserSession
from ai_travel_assistance.domain.users.security import (
    hash_password,
    hash_token,
    needs_rehash,
    new_session_token,
    verify_password,
)

ROLE_ADMIN = "admin"
ROLE_MEMBER = "member"
LAST_SEEN_UPDATE_INTERVAL = timedelta(minutes=5)


class AuthenticationError(ValueError):
    pass


class RateLimitExceededError(ValueError):
    def __init__(
            self,
            message: str = "Too many login attempts",
            *,
            retry_after: int,
    ) -> None:
        super().__init__(message)
        self.retry_after = max(1, retry_after)


class SlidingWindowRateLimiter:
    def __init__(self, *, max_attempts: int, window_seconds: int) -> None:
        if max_attempts < 1 or window_seconds < 1:
            raise ValueError("max_attempts and window_seconds must be positive")
        self.max_attempts = max_attempts
        self.window_seconds = window_seconds
        self.failures: dict[str, deque[float]] = defaultdict(deque)

    def prune(self, key: str, now: float) -> deque[float]:
        hits = self.failures[key]
        while hits and now - hits[0] >= self.window_seconds:
            hits.popleft()
        if not hits:
            self.failures.pop(key, None)
            return deque()
        return hits

    def check(self, key: str) -> None:
        now = time.monotonic()
        hits = self.prune(key, now)
        if len(hits) >= self.max_attempts:
            retry_after = math.ceil(self.window_seconds - (now - hits[0]))
            raise RateLimitExceededError(retry_after=retry_after)

    def record_failure(self, key: str) -> None:
        self.failures[key].append(time.monotonic())

    def reset(self, key: str) -> None:
        self.failures.pop(key, None)


@dataclass(frozen=True, slots=True)
class IssuedSession:
    token: str
    user: User


async def create_user(
        session: AsyncSession,
        *,
        email: str,
        display_name: str,
        password: str,
        role: str = ROLE_MEMBER,
) -> User:
    normalized_email = email.strip().lower()
    cleaned_name = display_name.strip()
    if not normalized_email or "@" not in normalized_email:
        raise ValueError("Invalid email address")
    if not cleaned_name:
        raise ValueError("Display name cannot be empty")

    role_obj = (await session.execute(select(Role).where(Role.name == role))).scalar_one_or_none()
    if role_obj is None:
        raise ValueError(f"Unknown role: {role}")

    password_hash = await asyncio.to_thread(hash_password, password)

    user = User(
        email=normalized_email,
        display_name=cleaned_name,
        password_hash=password_hash,
        role_id=role_obj.id,
    )
    session.add(user)
    await session.flush()
    await session.refresh(user, attribute_names=["role"])
    return user


async def authenticate(
        session: AsyncSession,
        *,
        email: str,
        password: str,
        ttl_hours: int,
        user_agent: str | None = None,
        ip_address: str | None = None,
) -> IssuedSession:
    normalized_email = email.strip().lower()
    stmt = select(User).where(User.email == normalized_email)
    user = (await session.execute(stmt)).scalar_one_or_none()

    ok = await asyncio.to_thread(
        verify_password,
        user.password_hash if user else None,
        password,
    )

    if not ok or user is None or not user.is_active:
        raise AuthenticationError("Invalid email or password")

    if needs_rehash(user.password_hash):
        user.password_hash = await asyncio.to_thread(
            hash_password,
            password,
            enforce_min_length=False,
        )

    token = new_session_token()
    session.add(
        UserSession(
            user_id=user.id,
            token_hash=hash_token(token),
            expires_at=utcnow() + timedelta(hours=ttl_hours),
            user_agent=(user_agent or "").strip()[:300] or None,
            ip_address=(ip_address or "").strip()[:64] or None,
        )
    )
    await session.flush()
    return IssuedSession(token=token, user=user)


async def resolve_session(
        session: AsyncSession,
        token: str,
        *,
        touch_last_seen: bool = True,
) -> User | None:
    now = utcnow()
    row = (
        await session.execute(
            select(UserSession, User)
            .join(User, User.id == UserSession.user_id)
            .where(
                UserSession.token_hash == hash_token(token),
                UserSession.revoked_at.is_(None),
                UserSession.expires_at > now,
                User.is_active.is_(True),
            )
        )
    ).one_or_none()
    if row is None:
        return None

    user_session, user = row
    if touch_last_seen and (now - user_session.last_seen_at) >= LAST_SEEN_UPDATE_INTERVAL:
        user_session.last_seen_at = now
        await session.flush()

    return user


async def revoke_session(session: AsyncSession, token: str) -> None:
    await session.execute(
        update(UserSession)
        .where(UserSession.token_hash == hash_token(token), UserSession.revoked_at.is_(None))
        .values(revoked_at=utcnow())
    )


async def revoke_all_sessions(session: AsyncSession, user_id: uuid.UUID) -> None:
    await session.execute(
        update(UserSession)
        .where(UserSession.user_id == user_id, UserSession.revoked_at.is_(None))
        .values(revoked_at=utcnow())
    )
