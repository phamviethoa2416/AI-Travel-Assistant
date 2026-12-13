from __future__ import annotations

from collections.abc import AsyncIterator

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from ai_travel_assistance.config import get_settings

_engines: dict[str, AsyncEngine] = {}
_sessionmakers: dict[str, async_sessionmaker[AsyncSession]] = {}


def create_engine(url: str, *, echo: bool = False) -> AsyncEngine:
    return create_async_engine(
        url,
        pool_pre_ping=True,
        pool_size=10,
        max_overflow=20,
        echo=echo,
    )


def create_sessionmaker(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )


def get_engine(url: str | None = None) -> AsyncEngine:
    settings = get_settings()
    db_url = url or str(settings.database_url)
    engine = _engines.get(db_url)
    if engine is None:
        engine = create_engine(db_url, echo=settings.env == "development")
        _engines[db_url] = engine
    return engine


def get_sessionmaker(url: str | None = None) -> async_sessionmaker[AsyncSession]:
    settings = get_settings()
    db_url = url or str(settings.database_url)
    maker = _sessionmakers.get(db_url)
    if maker is None:
        maker = create_sessionmaker(get_engine(db_url))
        _sessionmakers[db_url] = maker
    return maker


async def get_session() -> AsyncIterator[AsyncSession]:
    async with get_sessionmaker()() as session:
        try:
            yield session
            if session.in_transaction():
                await session.commit()
        except Exception:
            await session.rollback()
            raise


async def dispose(url: str | None = None) -> None:
    if url is not None:
        engine = _engines.pop(url, None)
        _sessionmakers.pop(url, None)
        if engine is not None:
            await engine.dispose()
        return

    engines = list(_engines.values())
    _engines.clear()
    _sessionmakers.clear()
    for engine in engines:
        await engine.dispose()
