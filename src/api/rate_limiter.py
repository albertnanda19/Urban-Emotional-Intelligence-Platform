"""Redis-based rate limiting for UEIP API.

Implements sliding window rate limiting using Redis sorted sets.
"""

from __future__ import annotations

import time
import uuid
from typing import Any

from fastapi import HTTPException, Request, status

from src.database.connection import get_database_manager
from src.utils.config_loader import get_settings
from src.utils.logger import get_logger, setup_logging

setup_logging()
LOGGER = get_logger(__name__)


class RateLimiter:
    """Sliding window rate limiter using Redis.

    This limiter uses Redis sorted sets to track request timestamps
    per client IP and endpoint, implementing a sliding window algorithm.
    """

    # Default limits
    DEFAULT_LIMITS = {
        "mood": {"max_requests": 60, "window_seconds": 60},  # 60 req/min
        "prediction": {"max_requests": 10, "window_seconds": 60},  # 10 req/min
        "default": {"max_requests": 100, "window_seconds": 60},  # 100 req/min
    }

    def __init__(self) -> None:
        """Initialize the rate limiter."""
        self.db_manager = get_database_manager()
        self.enabled = not get_settings().debug  # Disable in debug mode

    async def is_allowed(
        self,
        client_ip: str,
        endpoint: str,
        max_requests: int | None = None,
        window_seconds: int | None = None,
    ) -> tuple[bool, dict[str, Any]]:
        """Check if request is within rate limit.

        Args:
            client_ip: Client IP address.
            endpoint: Endpoint identifier (e.g., "mood/current").
            max_requests: Maximum allowed requests in window (optional).
            window_seconds: Window duration in seconds (optional).

        Returns:
            Tuple of (is_allowed, rate_limit_info).
        """
        if not self.enabled:
            return True, {"limit": -1, "remaining": -1, "reset": -1}

        # Determine limits
        if max_requests is None or window_seconds is None:
            # Infer from endpoint
            if "mood" in endpoint:
                limits = self.DEFAULT_LIMITS["mood"]
            elif "prediction" in endpoint:
                limits = self.DEFAULT_LIMITS["prediction"]
            else:
                limits = self.DEFAULT_LIMITS["default"]

            max_requests = max_requests or limits["max_requests"]
            window_seconds = window_seconds or limits["window_seconds"]

        # Redis key
        key = f"rl:{client_ip}:{endpoint}"

        now = time.time()
        window_start = now - window_seconds

        try:
            pipe = self.db_manager.redis.pipeline()

            # Remove old entries outside the window
            pipe.zremrangebyscore(key, 0, window_start)

            # Count current entries in window
            pipe.zcard(key)

            # Add new entry
            entry_id = str(uuid.uuid4())
            pipe.zadd(key, {entry_id: now})

            # Set expiry on the key
            pipe.expire(key, window_seconds)

            results = await pipe.execute()
            current_count = results[1]

            is_allowed = current_count <= max_requests

            # Calculate retry after if limited
            if not is_allowed:
                oldest = await self.db_manager.redis.zrange(key, 0, 0, withscores=True)
                if oldest:
                    retry_after = int(oldest[0][1] + window_seconds - now)
                else:
                    retry_after = window_seconds
            else:
                retry_after = 0

            info = {
                "limit": max_requests,
                "remaining": max(0, max_requests - current_count),
                "reset": int(now + window_seconds),
                "retry_after": retry_after if not is_allowed else None,
            }

            return is_allowed, info

        except Exception as e:
            LOGGER.error("Rate limiting failed", error=str(e), key=key)
            # Fail open - allow request if Redis is down
            return True, {"limit": -1, "remaining": -1, "reset": -1}

    async def check_rate_limit(
        self,
        request: Request,
        max_requests: int | None = None,
        window_seconds: int | None = None,
    ) -> None:
        """Check rate limit and raise exception if exceeded.

        Args:
            request: FastAPI request object.
            max_requests: Maximum allowed requests.
            window_seconds: Window duration.

        Raises:
            HTTPException: 429 if rate limit exceeded.
        """
        client_ip = self._get_client_ip(request)
        endpoint = request.url.path

        is_allowed, info = await self.is_allowed(
            client_ip, endpoint, max_requests, window_seconds
        )

        if not is_allowed:
            LOGGER.warning(
                "Rate limit exceeded",
                client_ip=client_ip,
                endpoint=endpoint,
                limit=info["limit"],
            )

            headers = {
                "Retry-After": str(info.get("retry_after", 60)),
                "X-RateLimit-Limit": str(info["limit"]),
                "X-RateLimit-Remaining": "0",
                "X-RateLimit-Reset": str(info["reset"]),
            }

            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded. Please try again later.",
                headers=headers,
            )

        # Add rate limit headers to response
        request.state.rate_limit_info = info

    def _get_client_ip(self, request: Request) -> str:
        """Extract client IP from request.

        Args:
            request: FastAPI request.

        Returns:
            Client IP address.
        """
        # Check X-Forwarded-For header (for requests behind proxy)
        forwarded_for = request.headers.get("X-Forwarded-For")
        if forwarded_for:
            return forwarded_for.split(",")[0].strip()

        # Check X-Real-IP header
        real_ip = request.headers.get("X-Real-IP")
        if real_ip:
            return real_ip

        # Fall back to direct client IP
        if request.client:
            return request.client.host

        return "unknown"


# Singleton instance
_rate_limiter: RateLimiter | None = None


async def get_rate_limiter() -> RateLimiter:
    """Get or create rate limiter singleton.

    Returns:
        RateLimiter instance.
    """
    global _rate_limiter
    if _rate_limiter is None:
        _rate_limiter = RateLimiter()
    return _rate_limiter


async def rate_limit_middleware(request: Request, call_next: Any) -> Any:
    """FastAPI middleware for rate limiting.

    Args:
        request: FastAPI request.
        call_next: Next handler.

    Returns:
        Response with rate limit headers.
    """
    limiter = await get_rate_limiter()

    # Apply default limits
    await limiter.check_rate_limit(request)

    response = await call_next(request)

    # Add rate limit headers from request state
    if hasattr(request.state, "rate_limit_info"):
        info = request.state.rate_limit_info
        if info["limit"] > 0:  # Only add if rate limiting was applied
            response.headers["X-RateLimit-Limit"] = str(info["limit"])
            response.headers["X-RateLimit-Remaining"] = str(info["remaining"])
            response.headers["X-RateLimit-Reset"] = str(info["reset"])

    return response
