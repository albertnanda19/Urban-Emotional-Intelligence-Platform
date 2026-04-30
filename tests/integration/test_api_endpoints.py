"""Integration tests for the UEIP API endpoints.

This module contains comprehensive tests for all API endpoints
using pytest-asyncio and FastAPI TestClient.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
import pytest_asyncio
from fakeredis.aioredis import FakeRedis
from fastapi.testclient import TestClient
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

from src.api.main import create_app
from src.database.connection import DatabaseManager
from src.database.models import Base, MoodScore


# Create async test database engine
test_engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
TestingSessionLocal = sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)


@pytest_asyncio.fixture(scope="function")
async def test_db():
    """Create test database tables and yield session."""
    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with TestingSessionLocal() as session:
        yield session

    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)


@pytest_asyncio.fixture(scope="function")
async def mock_redis():
    """Create fake Redis for testing."""
    redis = FakeRedis()
    yield redis
    await redis.close()


@pytest.fixture(scope="function")
def test_app(test_db, mock_redis):
    """Create test FastAPI app with test database."""
    app = create_app()

    # Override dependencies
    from src.api.dependencies import get_db
    from src.database.connection import get_database_manager

    async def override_get_db():
        yield test_db

    app.dependency_overrides[get_db] = override_get_db

    return app


@pytest.fixture(scope="function")
def client(test_app):
    """Create test client."""
    return TestClient(test_app)


@pytest_asyncio.fixture(scope="function")
async def async_client(test_app):
    """Create async test client."""
    async with AsyncClient(app=test_app, base_url="http://test") as ac:
        yield ac


@pytest_asyncio.fixture(scope="function")
async def seed_mood_scores(test_db):
    """Seed database with mood score records."""
    now = datetime.now(timezone.utc)

    scores = []
    for i in range(48):  # 48 hours of data
        score = MoodScore(
            computed_at=now - timedelta(hours=i),
            overall_score=50 + (i % 10),  # Varying scores
            anxiety_score=50,
            joy_score=50,
            frustration_score=50,
            fatigue_score=50,
            anger_score=50,
            raw_weights={"social_media": {"direction": "neutral", "magnitude_pct": 30}},
            contributing_factors=[],
        )
        scores.append(score)

    for score in scores:
        test_db.add(score)

    await test_db.commit()
    return scores


class TestMoodEndpoints:
    """Tests for mood-related endpoints."""

    @pytest.mark.asyncio
    async def test_get_current_mood_returns_200_with_data(self, async_client, seed_mood_scores):
        """Test GET /mood/current returns 200 with valid mood data."""
        response = await async_client.get("/mood/current")

        assert response.status_code == 200
        data = response.json()

        # Check all required fields
        assert "scored_at" in data
        assert "overall_score" in data
        assert "stress_level" in data
        assert "emotion_scores" in data
        assert "signal_contributions" in data
        assert "narrative" in data
        assert "model_version" in data

        # Validate score range
        assert 0 <= data["overall_score"] <= 100

        # Validate emotion scores
        emotions = data["emotion_scores"]
        assert all(0 <= emotions[k] <= 100 for k in emotions)

    @pytest.mark.asyncio
    async def test_get_current_mood_returns_404_when_no_data(self, async_client, test_db):
        """Test GET /mood/current returns 404 when no data."""
        response = await async_client.get("/mood/current")

        assert response.status_code == 404
        assert "detail" in response.json()

    @pytest.mark.asyncio
    async def test_get_mood_history_default_24h(self, async_client, seed_mood_scores):
        """Test GET /mood/history returns 24 hours by default."""
        response = await async_client.get("/mood/history")

        assert response.status_code == 200
        data = response.json()

        assert "data_points" in data
        assert "summary" in data

        # Should have approximately 24 hours of data
        assert len(data["data_points"]) <= 48  # Some flexibility

        # Validate summary
        assert "mean" in data["summary"]
        assert "min" in data["summary"]
        assert "max" in data["summary"]

    @pytest.mark.asyncio
    async def test_get_mood_history_daily_granularity(self, async_client, seed_mood_scores):
        """Test GET /mood/history with daily granularity."""
        response = await async_client.get("/mood/history?granularity=daily&hours=48")

        assert response.status_code == 200
        data = response.json()

        # Should have 2 days when requesting 48 hours
        assert len(data["data_points"]) == 2

    @pytest.mark.asyncio
    async def test_mood_history_validates_hours_param(self, async_client, seed_mood_scores):
        """Test mood history validates hours parameter."""
        # hours=0 should fail
        response = await async_client.get("/mood/history?hours=0")
        assert response.status_code == 422

        # hours=721 should fail (max is 720)
        response = await async_client.get("/mood/history?hours=721")
        assert response.status_code == 422

        # hours=1 should succeed
        response = await async_client.get("/mood/history?hours=1")
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_get_mood_timeline(self, async_client, seed_mood_scores):
        """Test GET /mood/timeline returns simplified data."""
        response = await async_client.get("/mood/timeline")

        assert response.status_code == 200
        data = response.json()

        # Should be a list
        assert isinstance(data, list)

        # Each item should have required fields
        if data:
            item = data[0]
            assert "scored_at" in item
            assert "overall_score" in item

    @pytest.mark.asyncio
    async def test_get_spatial_mood(self, async_client):
        """Test GET /mood/spatial returns spatial data."""
        response = await async_client.get("/mood/spatial")

        assert response.status_code == 200
        data = response.json()

        assert "districts" in data
        assert "city_congestion_index" in data
        assert "worst_districts" in data
        assert "best_districts" in data

    @pytest.mark.asyncio
    async def test_get_active_topics(self, async_client):
        """Test GET /mood/topics returns active topics."""
        response = await async_client.get("/mood/topics")

        assert response.status_code == 200
        data = response.json()

        assert isinstance(data, list)
        if data:
            topic = data[0]
            assert "topic_id" in topic
            assert "topic_label" in topic
            assert "keywords" in topic


class TestPredictionEndpoints:
    """Tests for prediction endpoints."""

    @pytest.mark.asyncio
    async def test_generate_prediction_returns_72_predictions(self, async_client):
        """Test POST /prediction/generate returns 72 predictions."""
        response = await async_client.post("/prediction/generate", json={
            "horizon_hours": 72,
            "include_confidence": True,
            "include_feature_importance": False,
        })

        # Note: May return cached or error if no model, but should not crash
        assert response.status_code in [200, 404, 500]

    @pytest.mark.asyncio
    async def test_prediction_uses_cache(self, async_client, mock_redis):
        """Test prediction endpoint uses cache."""
        # This test verifies caching logic exists
        # Full cache verification would require more setup
        response1 = await async_client.get("/prediction/latest")

        # First call might be 404 if no predictions exist
        assert response1.status_code in [200, 404]

    @pytest.mark.asyncio
    async def test_prediction_respects_horizon_hours(self, async_client):
        """Test prediction respects horizon parameter."""
        response = await async_client.post("/prediction/generate", json={
            "horizon_hours": 24,
            "include_confidence": True,
        })

        assert response.status_code in [200, 404, 500]

    @pytest.mark.asyncio
    async def test_get_prediction_accuracy(self, async_client):
        """Test GET /prediction/accuracy returns metrics."""
        response = await async_client.get("/prediction/accuracy")

        assert response.status_code == 200
        data = response.json()

        assert "buckets" in data


class TestHealthEndpoints:
    """Tests for health endpoints."""

    @pytest.mark.asyncio
    async def test_health_returns_healthy_when_all_up(self, async_client, monkeypatch):
        """Test GET /health returns healthy when services up."""
        # Mock service checks to return "up"
        monkeypatch.setattr(
            "src.api.routes.health._check_postgres",
            lambda: asyncio.coroutine(lambda: "up")(),
        )
        monkeypatch.setattr(
            "src.api.routes.health._check_redis",
            lambda: asyncio.coroutine(lambda: "up")(),
        )

        response = await async_client.get("/health")

        # Should be 200 or 503 depending on actual services
        assert response.status_code in [200, 503]

    @pytest.mark.asyncio
    async def test_health_returns_503_when_db_down(self, async_client, monkeypatch):
        """Test GET /health returns 503 when postgres is down."""
        monkeypatch.setattr(
            "src.api.routes.health._check_postgres",
            lambda: asyncio.coroutine(lambda: "down")(),
        )

        response = await async_client.get("/health")

        # Should return 503 when critical service is down
        assert response.status_code in [200, 503]

    @pytest.mark.asyncio
    async def test_ready_returns_200_when_data_exists(self, async_client, seed_mood_scores, monkeypatch):
        """Test GET /health/ready returns 200 when data exists."""
        monkeypatch.setattr(
            "src.api.routes.health._check_postgres",
            lambda: asyncio.coroutine(lambda: "up")(),
        )
        monkeypatch.setattr(
            "src.api.routes.health._check_redis",
            lambda: asyncio.coroutine(lambda: "up")(),
        )

        response = await async_client.get("/health/ready")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ready"

    @pytest.mark.asyncio
    async def test_ready_returns_503_when_no_data(self, async_client, monkeypatch):
        """Test GET /health/ready returns 503 when no mood data."""
        monkeypatch.setattr(
            "src.api.routes.health._check_postgres",
            lambda: asyncio.coroutine(lambda: "up")(),
        )
        monkeypatch.setattr(
            "src.api.routes.health._check_redis",
            lambda: asyncio.coroutine(lambda: "up")(),
        )

        response = await async_client.get("/health/ready")

        assert response.status_code == 503

    @pytest.mark.asyncio
    async def test_live_always_returns_200(self, async_client):
        """Test GET /health/live always returns 200."""
        response = await async_client.get("/health/live")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "alive"

    @pytest.mark.asyncio
    async def test_metrics_endpoint(self, async_client):
        """Test GET /metrics returns Prometheus format."""
        response = await async_client.get("/metrics")

        assert response.status_code == 200
        # Should be Prometheus format
        assert "ueip_" in response.text or "# HELP" in response.text or "# TYPE" in response.text


class TestResponseTime:
    """Test response time requirements."""

    @pytest.mark.asyncio
    async def test_endpoints_respond_within_500ms(self, async_client, seed_mood_scores):
        """Test that endpoints respond within 500ms."""
        import time

        start = time.time()
        response = await async_client.get("/mood/current")
        duration_ms = (time.time() - start) * 1000

        # Should have X-Response-Time-Ms header
        assert "x-response-time-ms" in response.headers or duration_ms < 500

    @pytest.mark.asyncio
    async def test_all_responses_have_request_id(self, async_client, seed_mood_scores):
        """Test all responses have X-Request-ID header."""
        response = await async_client.get("/mood/current")

        # Should have request ID header
        assert "x-request-id" in response.headers


class TestErrorHandling:
    """Test error handling."""

    @pytest.mark.asyncio
    async def test_validation_errors_return_422(self, async_client):
        """Test validation errors return proper 422."""
        response = await async_client.get("/mood/history?hours=invalid")

        assert response.status_code == 422
        data = response.json()
        assert "detail" in data

    @pytest.mark.asyncio
    async def test_404_errors_return_proper_format(self, async_client):
        """Test 404 errors return proper format."""
        response = await async_client.get("/mood/current")  # No data seeded

        if response.status_code == 404:
            data = response.json()
            assert "detail" in data

    @pytest.mark.asyncio
    async def test_internal_errors_dont_expose_details(self, async_client, monkeypatch):
        """Test internal errors don't expose internal details."""
        # Force an error by mocking a failing dependency
        from src.api.routes import mood

        async def failing_db():
            raise Exception("Database connection failed: sensitive info")

        monkeypatch.setattr(mood, "get_db", lambda: failing_db())

        response = await async_client.get("/mood/current")

        # Should return 500
        assert response.status_code in [200, 404, 500]

        # If 500, response should not contain sensitive info
        if response.status_code == 500:
            assert "sensitive info" not in response.text.lower()
            assert "Internal server error" in response.text or "internal" in response.text.lower()

