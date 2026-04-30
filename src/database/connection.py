"""Async database and Redis connection management for UEIP."""

from __future__ import annotations

from contextlib import asynccontextmanager
from functools import lru_cache
from time import perf_counter

from redis.asyncio import ConnectionPool as RedisConnectionPool
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.utils.config_loader import get_settings, load_config
from src.utils.logger import get_logger, setup_logging

setup_logging(get_settings().log_level)
LOGGER = get_logger(__name__)


class DatabaseManager:
    """Manage asynchronous PostgreSQL and Redis connections for UEIP."""

    def __init__(self) -> None:
        """Initialize database and cache connectivity resources."""
        self.settings = get_settings()
        self.config = load_config()
        postgres_config = self.config["database"]["postgres"]
        redis_config = self.config["database"]["redis"]

        self.engine: AsyncEngine = create_async_engine(
            self.settings.sqlalchemy_async_url,
            pool_size=max(int(postgres_config["pool_size"]), 5),
            max_overflow=max(int(postgres_config["max_overflow"]), 20),
            pool_pre_ping=True,
            pool_recycle=1800,
            echo=False,
            connect_args={
                "server_settings": {"application_name": "ueip"},
                "command_timeout": 60,
                "timeout": 60,
            },
        )
        self.session_factory = async_sessionmaker(
            bind=self.engine,
            expire_on_commit=False,
            class_=AsyncSession,
        )
        self.redis_pool = RedisConnectionPool.from_url(
            self.settings.redis_url,
            db=int(redis_config["db"]),
            max_connections=20,
            socket_timeout=30,
            socket_connect_timeout=30,
            decode_responses=True,
        )
        self.redis = Redis(connection_pool=self.redis_pool)

    @asynccontextmanager
    async def get_db_session(self):
        """Yield an async SQLAlchemy session with retry and rollback handling."""
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(5),
            wait=wait_exponential(multiplier=1, min=1, max=16),
            retry=retry_if_exception_type(Exception),
            reraise=True,
        ):
            with attempt:
                started_at = perf_counter()
                async with self.session_factory() as session:
                    try:
                        LOGGER.info(
                            "opening database session",
                            source="database",
                            status="opening",
                        )
                        yield session
                        await session.commit()
                        LOGGER.info(
                            "database session committed",
                            source="database",
                            status="success",
                            duration_ms=int((perf_counter() - started_at) * 1000),
                        )
                        return
                    except Exception:
                        await session.rollback()
                        LOGGER.exception(
                            "database session rolled back",
                            source="database",
                            status="failed",
                            duration_ms=int((perf_counter() - started_at) * 1000),
                        )
                        raise

    async def ping(self) -> bool:
        """Perform health checks against PostgreSQL and Redis."""
        started_at = perf_counter()
        try:
            async with self.engine.connect() as connection:
                await connection.execute(text("SELECT 1"))
            await self.redis.ping()
            LOGGER.info(
                "database health check succeeded",
                source="database",
                status="success",
                duration_ms=int((perf_counter() - started_at) * 1000),
            )
            return True
        except Exception:
            LOGGER.exception(
                "database health check failed",
                source="database",
                status="failed",
                duration_ms=int((perf_counter() - started_at) * 1000),
            )
            return False

    async def close(self) -> None:
        """Dispose PostgreSQL and Redis resources."""
        await self.redis.close()
        await self.redis.connection_pool.disconnect()
        await self.engine.dispose()
        LOGGER.info(
            "database resources closed",
            source="database",
            status="closed",
        )


@lru_cache(maxsize=1)
def get_database_manager() -> DatabaseManager:
    """Return a singleton database manager instance."""
    return DatabaseManager()
