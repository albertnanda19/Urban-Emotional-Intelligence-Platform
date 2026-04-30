"""FastAPI application entrypoint for the UEIP API."""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest, make_wsgi_app
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

from src.api.dependencies import add_request_headers
from src.api.rate_limiter import rate_limit_middleware
from src.api.routes.health import router as health_router
from src.api.routes.mood import router as mood_router
from src.api.routes.prediction import router as prediction_router
from src.database.connection import get_database_manager
from src.utils.config_loader import get_settings
from src.utils.logger import get_logger, setup_logging

setup_logging()
LOGGER = get_logger(__name__)


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Log all requests with timing information."""

    async def dispatch(self, request: Request, call_next: Any) -> Response:
        start_time = time.time()
        request_id = str(uuid.uuid4())
        request.state.request_id = request_id

        try:
            response = await call_next(request)
            duration_ms = (time.time() - start_time) * 1000

            log_data = {
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": round(duration_ms, 2),
                "client_ip": request.client.host if request.client else "unknown",
            }

            if response.status_code >= 500:
                LOGGER.error("Request failed", **log_data)
            elif response.status_code >= 400:
                LOGGER.warning("Request error", **log_data)
            else:
                LOGGER.info("Request completed", **log_data)

            return response

        except Exception as e:
            duration_ms = (time.time() - start_time) * 1000
            LOGGER.exception(
                "Request failed with exception",
                request_id=request_id,
                method=request.method,
                path=request.url.path,
                duration_ms=round(duration_ms, 2),
                error=str(e),
            )
            raise


class PrometheusMiddleware(BaseHTTPMiddleware):
    """Collect Prometheus metrics for all requests."""

    def __init__(self, app: Any) -> None:
        super().__init__(app)
        self.request_count = 0
        self.request_duration = 0.0

    async def dispatch(self, request: Request, call_next: Any) -> Response:
        from prometheus_client import Counter, Histogram

        # Define metrics
        http_requests_total = Counter(
            "ueip_http_requests_total",
            "Total HTTP requests",
            ["method", "path", "status_code"],
        )
        http_request_duration_seconds = Histogram(
            "ueip_http_request_duration_seconds",
            "HTTP request duration",
            ["method", "path"],
        )

        start_time = time.time()

        response = await call_next(request)

        duration = time.time() - start_time

        # Update metrics
        http_requests_total.labels(
            method=request.method,
            path=request.url.path,
            status_code=str(response.status_code),
        ).inc()

        http_request_duration_seconds.labels(
            method=request.method,
            path=request.url.path,
        ).observe(duration)

        return response


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler for startup/shutdown events."""
    # Startup
    LOGGER.info("UEIP API starting up...")

    try:
        # Initialize database connection pool
        db_manager = get_database_manager()
        await db_manager.ping()
        LOGGER.info("Database connection pool initialized")

        # Initialize Redis connection
        await db_manager.redis.ping()
        LOGGER.info("Redis connection initialized")

        # Log configuration
        settings = get_settings()
        LOGGER.info(
            "Configuration loaded",
            debug=settings.debug,
            log_level=settings.log_level,
        )

    except Exception as e:
        LOGGER.exception("Failed to initialize services", error=str(e))
        raise

    LOGGER.info("UEIP API started successfully")

    yield

    # Shutdown
    LOGGER.info("UEIP API shutting down...")

    try:
        # Close database pool
        await db_manager.engine.dispose()
        LOGGER.info("Database connection pool closed")

        # Close Redis
        await db_manager.redis.close()
        LOGGER.info("Redis connection closed")

    except Exception as e:
        LOGGER.exception("Error during shutdown", error=str(e))

    LOGGER.info("UEIP API stopped")


def create_app() -> FastAPI:
    """Build the complete FastAPI application instance.

    Returns:
        Configured FastAPI application.
    """
    settings = get_settings()

    application = FastAPI(
        title="Urban Emotional Intelligence Platform API",
        description="Real-time City Mood Score and Prediction API for Jakarta",
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        contact={
            "name": "UEIP Team",
            "email": "admin@ueip.io",
        },
        license_info={
            "name": "MIT",
        },
        lifespan=lifespan,
    )

    # Add CORS middleware
    origins = ["*"] if settings.debug else settings.cors_origins or ["*"]
    application.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Add compression middleware
    application.add_middleware(GZipMiddleware, minimum_size=1000)

    # Add custom middlewares
    application.add_middleware(RequestLoggingMiddleware)
    application.add_middleware(PrometheusMiddleware)

    # Include routers
    application.include_router(health_router)
    application.include_router(mood_router)
    application.include_router(prediction_router)

    # Exception handlers
    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        """Handle validation errors."""
        LOGGER.warning(
            "Validation error",
            path=request.url.path,
            errors=exc.errors(),
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "detail": "Validation error",
                "errors": [{"field": e["loc"][-1] if e["loc"] else "body", "message": e["msg"]} for e in exc.errors()],
            },
        )

    @application.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        """Handle HTTP exceptions."""
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail},
            headers=getattr(exc, "headers", None) or {},
        )

    @application.exception_handler(Exception)
    async def generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        """Handle all unhandled exceptions."""
        LOGGER.exception(
            "Unhandled exception",
            path=request.url.path,
            error=str(exc),
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error"},
        )

    # Prometheus metrics endpoint
    @application.get("/metrics", response_class=PlainTextResponse)
    async def metrics() -> str:
        """Prometheus metrics endpoint."""
        return generate_latest().decode("utf-8")

    # Root endpoint
    @application.get("/")
    async def root() -> dict[str, Any]:
        """Root endpoint with API info."""
        return {
            "name": "Urban Emotional Intelligence Platform API",
            "version": "1.0.0",
            "docs": "/docs",
            "health": "/health",
        }

    return application


app = create_app()
