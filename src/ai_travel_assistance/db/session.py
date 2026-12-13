from __future__ import annotations

from collections.abc import AsyncIterator
from functools import lru_cache

from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine, async_sessionmaker, AsyncSession

from ai_travel_assistance.config import get_settings


@lru_cache
def get_engine(url: str | None = None) -> AsyncEngine:
    settings = get_settings()
    db_url = url or str(settings.database_url)
    return create_async_engine(
        db_url,
        pool_pre_ping=True,
        pool_size=10,
        max_overflow=20
    )


@lru_cache
def get_sessionmaker(url: str | None = None) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(
        bind=get_engine(url),
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )


async def get_session() -> AsyncIterator[AsyncSession]:
    async with get_sessionmaker()() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def dispose(url: str | None = None) -> None:
    engine = get_engine(url)
    await engine.dispose()
    get_sessionmaker.cache_clear()
    get_engine.cache_clear()
