"""FastAPI dependency injection functions for UEIP API.

This module provides reusable dependencies for database sessions,
caching, model access, and API key validation.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Header, HTTPException, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from src.database.connection import get_database_manager
from src.fusion.mood_scorer import MoodScorer
from src.prediction.predictor import CityMoodPredictor
from src.utils.config_loader import get_settings
from src.utils.logger import get_logger, setup_logging

setup_logging()
LOGGER = get_logger(__name__)

# Singleton instances
_mood_scorer: MoodScorer | None = None
_predictor: CityMoodPredictor | None = None


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """Yield async database session.

    Yields:
        AsyncSession for database operations.
    """
    db_manager = get_database_manager()
    async with db_manager.get_db_session() as session:
        try:
            yield session
        finally:
            await session.close()


async def get_redis() -> Any:
    """Return Redis client from pool.

    Returns:
        Redis client instance.
    """
    db_manager = get_database_manager()
    return db_manager.redis


async def get_mood_scorer() -> MoodScorer:
    """Return singleton MoodScorer instance.

    Returns:
        MoodScorer singleton.
    """
    global _mood_scorer
    if _mood_scorer is None:
        _mood_scorer = MoodScorer()
    return _mood_scorer


async def get_predictor() -> CityMoodPredictor:
    """Return singleton CityMoodPredictor instance.

    Returns:
        CityMoodPredictor singleton.
    """
    global _predictor
    if _predictor is None:
        _predictor = CityMoodPredictor()
    return _predictor


async def get_cache_or_compute(
    cache_key: str,
    ttl: int,
    compute_func: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    """Generic cache-aside helper.

    Tries cache first, computes on miss, writes to cache after compute.

    Args:
        cache_key: Redis cache key.
        ttl: Time-to-live in seconds.
        compute_func: Function to compute value on cache miss.

    Returns:
        Cached or computed value.
    """
    db_manager = get_database_manager()

    # Try cache first
    cached = await db_manager.redis.get(cache_key)
    if cached:
        try:
            return json.loads(cached)
        except json.JSONDecodeError:
            pass

    # Compute on miss
    result = compute_func()

    # Write to cache
    await db_manager.redis.setex(cache_key, ttl, json.dumps(result))

    return result


async def verify_api_key(x_api_key: str | None = Header(None)) -> None:
    """Optional API key validation.

    Skips validation if API_KEY not configured in environment.

    Args:
        x_api_key: API key from request header.

    Raises:
        HTTPException: If API key is invalid.
    """
    settings = get_settings()
    expected_key = getattr(settings, 'api_key', None)

    # Skip if no API key configured
    if not expected_key:
        return

    # Validate if key is configured
    if x_api_key != expected_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key",
        )


async def add_request_headers(request: Request, call_next: Callable) -> Any:
    """Add X-Request-ID and timing headers to responses.

    Args:
        request: FastAPI request.
        call_next: Next middleware/handler.

    Returns:
        Response with added headers.
    """
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id

    start_time = __import__('time').time()
    response = await call_next(request)

    duration_ms = int((__import__('time').time() - start_time) * 1000)

    response.headers["X-Request-ID"] = request_id
    response.headers["X-Response-Time-Ms"] = str(duration_ms)

    return response
