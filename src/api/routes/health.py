"""Health endpoint definitions for the UEIP API."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import aiohttp
from fastapi import APIRouter, HTTPException, status
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.dependencies import get_db
from src.api.schemas.models import HealthResponse
from src.database.connection import get_database_manager
from src.utils.config_loader import get_settings
from src.utils.logger import get_logger, setup_logging

setup_logging()
LOGGER = get_logger(__name__)
router = APIRouter(prefix="/health", tags=["Health"])


async def _check_postgres() -> str:
    """Check PostgreSQL health."""
    try:
        db_manager = get_database_manager()
        async with db_manager.get_db_session() as session:
            await session.execute(text("SELECT 1"))
        return "up"
    except Exception:
        return "down"


async def _check_redis() -> str:
    """Check Redis health."""
    try:
        db_manager = get_database_manager()
        await asyncio.wait_for(db_manager.redis.ping(), timeout=1.0)
        return "up"
    except Exception:
        return "down"


async def _check_kafka() -> str:
    """Check Kafka health (placeholder)."""
    # Would check Kafka producer connection
    return "up"


async def _check_mlflow() -> str:
    """Check MLflow health."""
    try:
        settings = get_settings()
        timeout = aiohttp.ClientTimeout(total=3)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(settings.mlflow_tracking_uri) as resp:
                return "up" if resp.status < 500 else "slow"
    except Exception:
        return "down"


async def _get_latest_mood_age() -> int | None:
    """Get age of latest mood data in minutes."""
    try:
        db_manager = get_database_manager()
        from src.database.models import MoodScore
        async with db_manager.get_db_session() as session:
            result = await session.execute(select(MoodScore).order_by(MoodScore.computed_at.desc()).limit(1))
            mood = result.scalar_one_or_none()
            if mood:
                age = (datetime.now(timezone.utc) - mood.computed_at).total_seconds() / 60
                return int(age)
    except Exception:
        pass
    return None


@router.get("", response_model=HealthResponse)
async def get_health() -> HealthResponse:
    """Get comprehensive system health status."""
    # Check all services concurrently
    postgres_status, redis_status, kafka_status, mlflow_status = await asyncio.gather(
        _check_postgres(),
        _check_redis(),
        _check_kafka(),
        _check_mlflow(),
    )

    services = {
        "postgres": postgres_status,
        "redis": redis_status,
        "kafka": kafka_status,
        "mlflow": mlflow_status,
    }

    # Determine overall status
    critical_down = postgres_status == "down" or redis_status == "down"
    data_age = await _get_latest_mood_age()
    data_stale = data_age is not None and data_age > 60

    if critical_down:
        status = "unhealthy"
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=HealthResponse(
            status="unhealthy",
            version="1.0.0",
            timestamp=datetime.now(timezone.utc),
            services=services,
            latest_mood_age_minutes=data_age,
        ).model_dump())
    elif any(s == "down" or s == "slow" for s in services.values()) or data_stale:
        status = "degraded"
    else:
        status = "healthy"

    return HealthResponse(
        status=status,
        version="1.0.0",
        timestamp=datetime.now(timezone.utc),
        services=services,
        latest_mood_age_minutes=data_age,
    )


@router.get("/ready")
async def get_ready() -> dict:
    """Kubernetes readiness probe. Returns 200 only if ready to serve traffic."""
    # Check critical services
    postgres_ok = await _check_postgres() == "up"
    redis_ok = await _check_redis() == "up"

    # Check if mood data exists
    has_data = await _get_latest_mood_age() is not None

    if postgres_ok and redis_ok and has_data:
        return {"status": "ready"}

    raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail={
        "status": "not_ready",
        "postgres": "up" if postgres_ok else "down",
        "redis": "up" if redis_ok else "down",
        "has_data": has_data,
    })


@router.get("/live")
async def get_live() -> dict:
    """Kubernetes liveness probe. Returns 200 if process is alive."""
    return {"status": "alive"}
